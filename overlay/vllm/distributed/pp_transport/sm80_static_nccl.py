# SPDX-License-Identifier: Apache-2.0
"""Experimental C1 PP transport for the pinned Kimi SM80 port.

The sender and receiver derive the same unpadded row count from SchedulerOutput.
Only small batches use the fast path. No per-step CPU tensor dictionary metadata.
The standard vLLM transport handles all other batches. Optional graph mode
captures NCCL P2P and receive-side reconstruction on dedicated communicators.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import (
    get_pp_group, get_tp_group, get_world_group,
)
from vllm.distributed.pp_transport import PPBroadcast
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class Field:
    key: str
    dtype: torch.dtype
    tail: tuple[int, ...]

    def elements(self, rows: int) -> int:
        return rows * math.prod(self.tail)


def fields_of(tensors: dict[str, torch.Tensor]) -> tuple[Field, ...]:
    return tuple(
        Field(k, t.dtype, tuple(t.shape[1:]))
        for k, t in sorted(tensors.items())
    )


def align(n: int, alignment: int = 16) -> int:
    return (n + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Slot:
    field: Field
    count: int
    split: bool
    offset: int
    nbytes: int


def packet_layout(fields: tuple[Field, ...], rows: int, tp: int):
    if rows < 1 or tp < 1:
        raise ValueError("positive rows and TP required")
    slots = []
    offset = 0
    for field in fields:
        count = field.elements(rows)
        if count < 1:
            raise ValueError("empty PP tensor not supported")
        split = count % tp == 0 and tp > 1
        wire_count = count // tp if split else count
        nbytes = wire_count * torch.empty((), dtype=field.dtype).element_size()
        slots.append(Slot(field, count, split, offset, nbytes))
        offset = align(offset + nbytes)
    return tuple(slots), offset


def wire_view(t: torch.Tensor, slot: Slot, tp: int, tp_rank: int):
    flat = t.contiguous().view(-1)
    if slot.split:
        flat = flat.view(tp, -1)[tp_rank]
    return flat.view(torch.uint8)


def pack_packet(tensors, packet, slots, size, tp, rank, fused):
    sources = [wire_view(tensors[s.field.key], s, tp, rank) for s in slots]
    if fused:
        from vllm.distributed.pp_transport.sm80_pp_pack import pack

        pack(sources, packet, slots, size)
    else:
        packet.zero_()
        for slot, src in zip(slots, sources):
            packet[slot.offset:slot.offset + slot.nbytes].copy_(src)
    # Temporaries and copies run on the allocation stream.


def unpack_packet(packet, gathered, out, slots, size, tp, fused):
    if fused:
        from vllm.distributed.pp_transport.sm80_pp_pack import unpack

        dest = [out[s.field.key].view(-1).view(torch.uint8) for s in slots]
        unpack(packet, gathered, dest, slots, size, tp)
    else:
        matrix = gathered.view(tp, size) if gathered is not None else None
        for slot in slots:
            lo, hi = slot.offset, slot.offset + slot.nbytes
            dst = out[slot.field.key].view(-1).view(torch.uint8)
            if slot.split:
                assert matrix is not None
                dst.view(tp, -1).copy_(matrix[:, lo:hi])
            else:
                dst.copy_(packet[lo:hi])


class Edge:
    """Bounded, preallocated buffers for one PP edge."""
    def __init__(self, fields, max_rows, tp, device, mode, receiver):
        self.fields = fields
        self.tp = tp
        self.mode = mode
        self.plans = {
            rows: packet_layout(fields, rows, tp)
            for rows in range(1, max_rows + 1)
        }
        if not fields:
            raise ValueError("missing PP receiver schema")
        if mode in ("packed", "graph"):
            capacity = max(size for _, size in self.plans.values())
            self.packet = torch.empty(capacity, dtype=torch.uint8, device=device)
            # Padding is deterministic; never send uninitialized padding bytes.
            self.packet.zero_()
            self.gathered = (
                torch.empty(tp * capacity, dtype=torch.uint8, device=device)
                if receiver and any(s.split for slots, _ in self.plans.values() for s in slots)
                else None
            )
        else:
            self.shards = {}
            if receiver:
                for f in fields:
                    capacity = max(
                        (s.count // tp for slots, _ in self.plans.values()
                         for s in slots if s.field == f and s.split),
                        default=0,
                    )
                    if capacity:
                        self.shards[f.key] = torch.empty(
                            capacity, dtype=f.dtype, device=device
                        )


class PackedSampledBroadcast(PPBroadcast):
    """One NCCL broadcast for sampled int64 tokens and int32 counts.

    Draft broadcast remains separate: proposals are produced later.
    Receivers own a new packet each step, because PPHandler's pending ring
    retains views across steps. Sender reuses one packet on broadcast_stream.
    """
    def __init__(self, original, max_sample_len, device):
        self.group = original.group
        self.src = original.src
        self.device = device
        self.max_sample_len = max_sample_len
        self.packet = torch.empty(
            8 * max_sample_len + 8, dtype=torch.uint8, device=device
        )

    def _validate(self, token_shape, count_shape):
        if (len(token_shape) != 2 or token_shape[0] != 1
                or not 1 <= token_shape[1] <= self.max_sample_len
                or tuple(count_shape) != (2, 1)):
            raise RuntimeError("static sampled broadcast requires C1")
        return 8 * token_shape[1]

    def send(self, tensors):
        tokens, counts = tensors["tokens"], tensors["counts"]
        n = self._validate(tokens.shape, counts.shape)
        if tokens.dtype != torch.int64 or counts.dtype != torch.int32:
            raise RuntimeError("unexpected PP sampled dtype")
        packet = self.packet[:n + 8]
        packet[:n].copy_(tokens.contiguous().view(-1).view(torch.uint8))
        packet[n:].copy_(counts.contiguous().view(-1).view(torch.uint8))
        dist.broadcast(packet, src=self.src, group=self.group)

    def recv(self, shapes):
        n = self._validate(shapes["tokens"], shapes["counts"])
        packet = torch.empty(n + 8, dtype=torch.uint8, device=self.device)
        dist.broadcast(packet, src=self.src, group=self.group)
        return {
            "tokens": packet[:n].view(torch.int64).view(shapes["tokens"]),
            "counts": packet[n:].view(torch.int32).view(shapes["counts"]),
        }


class StaticNcclPP:
    """Use known scheduler row counts and a one-time schema exchange.

    A mode/schema mismatch is an error, never a local runtime fallback after a
    peer posted its receive. All PP/TP ranks make the same dispatch decision.
    """
    def __init__(self, worker, mode: str, max_rows: int, pack_sampled: bool,
                 fused_pack: bool = False):
        from vllm.distributed.pp_transport import NcclBroadcast

        self.pp = get_pp_group()
        self.tp = get_tp_group()
        self.max_rows = max_rows
        self.mode = mode
        self.fused_pack = fused_pack
        self.graph_transport = None
        runner = worker.model_runner
        config = worker.vllm_config
        persistent = runner.intermediate_tensors
        self.persistent = None if persistent is None else persistent.tensors
        handler = runner.pp_handler
        reasons = []
        if mode not in ("direct", "packed", "graph") or not 1 <= max_rows <= 8:
            reasons.append("invalid static PP mode or row limit")
        if fused_pack and mode not in ("packed", "graph"):
            reasons.append("fused pack needs packed or graph transport")
        if self.pp.world_size < 2 or self.tp.world_size not in (8, 16):
            reasons.append("requires PP>1 and TP8/16")
        if torch.cuda.get_device_capability() != (8, 0):
            reasons.append("SM80 required")
        if config.scheduler_config.max_num_seqs != 1:
            reasons.append("C1 scheduler required")
        if runner.dp_size != 1 or runner.dcp_size != 1 or runner.pcp_manager is not None:
            reasons.append("DP/DCP/PCP unsupported")
        # The effective adaptive manager is constructed only at KV init,
        # after this transport. Check the config as well as the live object.
        if (runner.adaptive_verification is not None or
                getattr(config.speculative_config, "enable_adaptive_verification", False)):
            reasons.append("adaptive verification changes row count")
        if runner.is_pooling_model or getattr(config.model_config, "enable_sleep_mode", False):
            reasons.append("pooling and sleep mode unsupported")
        if getattr(config.model_config, "enable_prompt_embeds", False):
            reasons.append("prompt embedding mode unsupported")
        if handler is not None and not self.pp.is_first_rank:
            if not set(handler.upstream_aux_keys).issubset(self.persistent or {}):
                reasons.append("missing upstream auxiliary state buffers")
        if handler is None or handler.sequence_sharded or handler.relay_positions:
            reasons.append("unsupported PP handler/sequence sharding/position relay")
        if runner.is_encoder_decoder:
            reasons.append("encoder-decoder unsupported")
        if worker._pp_transport is not None or worker._pp_all_gather_tensors is not None:
            reasons.append("requires unmodified NCCL TP-shard contract")
        if pack_sampled and (handler is None or not isinstance(
                handler.broadcasts.get("sampled"), NcclBroadcast)):
            reasons.append("sampled broadcast is not the stock NCCL backend")
        if self.pp.is_first_rank != (self.persistent is None):
            reasons.append("unexpected persistent PP tensors")

        fields = ()
        if self.persistent is not None:
            fields = fields_of(self.persistent)
            if not fields:
                reasons.append("empty receiver schema")
            if fused_pack and len(fields) > 16:
                reasons.append("fused pack supports at most 16 fields per PP edge")
            for t in self.persistent.values():
                if (not t.is_cuda or not t.is_contiguous() or t.ndim < 1
                        or t.shape[0] < max_rows or math.prod(t.shape[1:]) == 0
                        or t.dtype not in (torch.bfloat16, torch.float16,
                                           torch.float32, torch.int32, torch.int64)):
                    reasons.append("unsupported persistent tensor layout")

        # Collective startup agreement across all ranks, including every TP
        # replica. The PP transport cannot safely fall back rank by rank.
        world = get_world_group()
        local = (self.pp.rank_in_group, self.tp.rank_in_group, mode, max_rows,
                 pack_sampled, fused_pack, fields, tuple(reasons))
        all_specs = [None] * world.world_size
        dist.all_gather_object(all_specs, local, group=world.cpu_group)
        expected = self.pp.world_size * self.tp.world_size
        if world.world_size != expected:
            raise RuntimeError("static PP requires exactly one TP x PP world")
        if any(entry[7] for entry in all_specs):
            raise RuntimeError("static PP startup rejected: " + repr(
                [(e[0], e[1], e[7]) for e in all_specs if e[7]]
            ))
        if len({e[:2] for e in all_specs}) != expected or any(
                e[2:6] != local[2:6] for e in all_specs):
            raise RuntimeError("inconsistent static PP rank/config")
        stage_fields = {}
        for stage, tp_rank, _, _, _, _, spec, _ in all_specs:
            if stage in stage_fields and stage_fields[stage] != spec:
                raise RuntimeError("TP replicas disagree on PP schema")
            stage_fields[stage] = spec

        stage = self.pp.rank_in_group
        device = worker.device
        self.send_edge = None
        self.recv_edge = None
        self.send_refs: list[torch.Tensor] = []
        # Each stage's send schema is the next stage's receiver schema, including
        # all DSpark aux hidden-state keys. Different PP edges may differ.
        if not self.pp.is_last_rank:
            self.send_edge = Edge(stage_fields[stage + 1], max_rows,
                                  self.tp.world_size, device, mode, False)
        if not self.pp.is_first_rank:
            self.recv_edge = Edge(stage_fields[stage], max_rows,
                                  self.tp.world_size, device, mode, True)
        if pack_sampled:
            handler.broadcasts["sampled"] = PackedSampledBroadcast(
                handler.broadcasts["sampled"], handler.max_sample_len, device
            )
        if mode == "graph":
            from vllm.distributed.pp_transport.sm80_pp_graph import GraphPP

            self.graph_transport = GraphPP(self, device)
        self.logged_send = False
        self.logged_recv = False
        logger.info("SM80 static PP enabled: mode=%s rows<=%d sampled=%s fused_pack=%s",
                    mode, max_rows, pack_sampled, fused_pack)

    def eligible(self, scheduler_output):
        rows = scheduler_output.total_num_scheduled_tokens
        # Adaptive verification, DP padding, PCP and sequence sharding are
        # excluded at startup, so these rows match the unpadded model output.
        scheduled = scheduler_output.num_scheduled_tokens
        return (1 <= rows <= self.max_rows and len(scheduled) == 1
                and next(iter(scheduled.values())) == rows)

    def send(self, tensors, rows):
        edge = self.send_edge
        assert edge is not None
        if fields_of(tensors) != edge.fields or any(
                t.shape[0] != rows or not t.is_cuda for t in tensors.values()):
            raise RuntimeError("static PP send schema/rows mismatch; abort run")
        slots, size = edge.plans[rows]
        dst = self.pp.ranks[self.pp.rank_in_group + 1]
        group = self.pp.device_group
        tp, r = self.tp.world_size, self.tp.rank_in_group
        self.send_refs = []
        handles = []
        if self.mode in ("packed", "graph"):
            packet = edge.packet[:size]
            pack_packet(tensors, packet, slots, size, tp, r, self.fused_pack)
            if self.graph_transport is not None:
                handles = self.graph_transport.send(rows)
            else:
                handles.append(dist.isend(packet, dst=dst, group=group))
            packet.record_stream(torch.cuda.current_stream(packet.device))
            self.send_refs.append(packet)
        else:
            for slot in slots:
                t = tensors[slot.field.key].contiguous().view(-1)
                if slot.split:
                    t = t.view(tp, -1)[r]
                handles.append(dist.isend(t, dst=dst, group=group))
                t.record_stream(torch.cuda.current_stream(t.device))
                self.send_refs.append(t)
        # Worker waits these handles before another step can overwrite buffers.
        if not self.logged_send:
            logger.info("SM80 static PP send selected: %s rows=%d", self.mode, rows)
            self.logged_send = True
        return handles

    def recv(self, rows):
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        edge = self.recv_edge
        assert edge is not None and self.persistent is not None
        slots, size = edge.plans[rows]
        src = self.pp.ranks[self.pp.rank_in_group - 1]
        group = self.pp.device_group
        tp, tp_group = self.tp.world_size, self.tp.device_group
        out = {k: t[:rows] for k, t in self.persistent.items()}
        handles, postprocess = [], []
        if self.graph_transport is not None:
            if not self.logged_recv:
                logger.info("SM80 static PP recv selected: graph rows=%d", rows)
                self.logged_recv = True
            return self.graph_transport.recv(rows)
        if self.mode == "packed":
            packet = edge.packet[:size]
            handles.append(dist.irecv(packet, src=src, group=group))

            def unpack():
                gathered = None
                if any(s.split for s in slots):
                    assert edge.gathered is not None
                    gathered = edge.gathered[:tp * size]
                    dist.all_gather_into_tensor(gathered, packet, group=tp_group)
                unpack_packet(packet, gathered, out, slots, size, tp,
                              self.fused_pack)
            postprocess.append(unpack)
        else:
            for slot in slots:
                key = slot.field.key
                flat = out[key].view(-1)
                if slot.split:
                    shard = edge.shards[key][:slot.count // tp]
                    handles.append(dist.irecv(shard, src=src, group=group))

                    def gather(flat=flat, shard=shard):
                        dist.all_gather_into_tensor(flat, shard, group=tp_group)
                    postprocess.append(gather)
                else:
                    handles.append(dist.irecv(flat, src=src, group=group))
        if not self.logged_recv:
            logger.info("SM80 static PP recv selected: %s rows=%d", self.mode, rows)
            self.logged_recv = True
        # The stock lazy-wait wrapper orders all receives and TP gathers on the
        # compute stream before the model reads its persistent graph inputs.
        return AsyncIntermediateTensors(out, comm_handles=handles,
                                        comm_postprocess=postprocess)

    def close(self):
        if self.graph_transport is not None:
            self.graph_transport.close()
            self.graph_transport = None
        self.send_refs.clear()
