# SPDX-License-Identifier: Apache-2.0
"""Experimental per-edge NCCL CUDA Graphs for static SM80 C1 PP.

Raw NCCL communicators are independent from model/stock PP communicators.
Both peers warm up, capture and replay each width in the same order.
No graph-captured collective is substituted unilaterally.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from vllm import envs
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger

logger = init_logger(__name__)


class _SendFence:
    """The worker waits this fence before the next step reuses the packet."""
    def __init__(self, event):
        self.event = event

    def wait(self):
        torch.cuda.current_stream().wait_event(self.event)


class GraphPP:
    """Per-width graphs on a pair communicator for each PP edge.

    Outgoing: pack into a fixed byte packet, replay one NCCL send graph.
    Incoming: replay NCCL receive, TP all-gather and unpack on a side stream.
    The stock lazy intermediate wrapper waits for the receive event on first
    use. The receiving stage's model CUDA graph uses the same input addresses.
    """
    @torch.inference_mode()
    def __init__(self, transport, device):
        from vllm.distributed.pp_transport.sm80_static_nccl import unpack_packet

        self.transport = transport
        self.device = device
        pp, tp = transport.pp, transport.tp
        world = get_world_group()
        stage = pp.rank_in_group
        cpu = world.cpu_group
        self.send_comm = self.recv_comm = self.tp_comm = None
        self.send_graphs = {}
        self.recv_graphs = {}
        self.recv_stream = torch.cuda.Stream(device=device)
        self.recv_done = torch.cuda.Event()
        self.send_done = torch.cuda.Event()
        capture_stream = torch.cuda.Stream(device=device)
        # Agree on availability before any rank enters raw NCCL initialization.
        reason = None
        outgoing_id = None
        try:
            if envs.VLLM_DISABLE_PYNCCL:
                raise RuntimeError("VLLM_DISABLE_PYNCCL is set")
            lib = NCCLLibrary()
            if lib.ncclGetRawVersion() < 20900:
                raise RuntimeError("NCCL >=2.9 required")
            if not pp.is_last_rank:
                uid = lib.ncclGetUniqueId()
                outgoing_id = bytes(int(x) & 255 for x in uid.internal)
        except Exception as exc:
            reason = repr(exc)
        failures = [None] * world.world_size
        dist.all_gather_object(failures, reason, group=cpu)
        if any(failures):
            raise RuntimeError("static PP graph prerequisites: " + repr(failures))

        ids = [None] * pp.world_size
        dist.all_gather_object(ids, outgoing_id, group=pp.cpu_group)
        # One independent 2-rank communicator per edge/TP lane. All ranks
        # enter edge initialization in global stage order; the stage barriers
        # are startup-only. This avoids reuse of a model or stock P2P comm.
        for edge_index in range(pp.world_size - 1):
            if stage == edge_index or stage == edge_index + 1:
                comm = PyNcclCommunicator.from_unique_id_bytes(
                    ids[edge_index], rank=stage-edge_index,
                    world_size=2, device=device,
                )
                if comm.disabled:
                    raise RuntimeError("raw NCCL edge communicator disabled")
                if stage == edge_index:
                    self.send_comm = comm
                else:
                    self.recv_comm = comm
            dist.barrier(group=cpu)
        if not pp.is_first_rank:
            # Dedicated gather communicator for each receiving TP stage.
            # Every member of this TP group participates.
            self.tp_comm = PyNcclCommunicator(tp.cpu_group, device=device)
            if self.tp_comm.disabled:
                raise RuntimeError("raw NCCL TP gather communicator disabled")
        dist.barrier(group=cpu)

        def sync_capture_stream():
            capture_stream.synchronize()
            dist.barrier(group=cpu)

        # Warm up, capture, then replay once with a different byte value.
        # This is a startup wire check, not the full distributed parity test.
        for edge_index in range(pp.world_size - 1):
            sending = stage == edge_index
            receiving = stage == edge_index + 1
            participating = sending or receiving
            edge = transport.send_edge if sending else transport.recv_edge
            for rows in range(1, transport.max_rows + 1):
                if participating:
                    slots, size = edge.plans[rows]
                    packet = edge.packet[:size]
                    gathered = None
                    out = None
                    if receiving:
                        out = {k: t[:rows] for k, t in transport.persistent.items()}
                        if any(s.split for s in slots):
                            gathered = edge.gathered[:tp.world_size * size]

                    def ops():
                        if sending:
                            self.send_comm.send(packet, dst=1, stream=capture_stream)
                        else:
                            self.recv_comm.recv(packet, src=0, stream=capture_stream)
                            if gathered is not None:
                                self.tp_comm.all_gather(gathered, packet,
                                                        stream=capture_stream)
                            unpack_packet(packet, gathered, out, slots, size,
                                          tp.world_size, transport.fused_pack)

                    capture_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(capture_stream):
                        if sending:
                            packet.fill_(17)
                        ops()
                sync_capture_stream()
                if participating:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream):
                        ops()
                    if sending:
                        self.send_graphs[rows] = graph
                    else:
                        self.recv_graphs[rows] = graph
                dist.barrier(group=cpu)
                if participating:
                    with torch.cuda.stream(capture_stream):
                        if sending:
                            packet.fill_(31 + rows)
                        graph.replay()
                sync_capture_stream()
                ok = True
                if receiving:
                    ok = bool(torch.all(packet == 31 + rows).item())
                    # Every actual field (including the gather reconstruction)
                    # must contain the replay value, ignoring alignment holes.
                    for t in out.values():
                        ok = ok and bool(torch.all(
                            t.view(-1).view(torch.uint8) == 31 + rows).item())
                checks = [None] * world.world_size
                dist.all_gather_object(checks, ok, group=cpu)
                if not all(checks):
                    raise RuntimeError(f"static PP graph wire check failed edge={edge_index} rows={rows}")
        # Restore dummy/capture inputs to known zeros after the wire check.
        if transport.persistent is not None:
            for t in transport.persistent.values():
                t.zero_()
        for edge in (transport.send_edge, transport.recv_edge):
            if edge is not None:
                edge.packet.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu)
        logger.info("SM80 static PP NCCL graph capture ready: send=%d recv=%d",
                    len(self.send_graphs), len(self.recv_graphs))

    def send(self, rows):
        self.send_graphs[rows].replay()
        self.send_done.record(torch.cuda.current_stream(self.device))
        return [_SendFence(self.send_done)]

    def recv(self, rows):
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        main = torch.cuda.current_stream(self.device)
        self.recv_stream.wait_stream(main)
        with torch.cuda.stream(self.recv_stream):
            self.recv_graphs[rows].replay()
            self.recv_done.record(self.recv_stream)

        def wait():
            torch.cuda.current_stream(self.device).wait_event(self.recv_done)

        # Same persistent tensors/addresses are already wired to the model
        # CUDA graph. The worker accesses .tensors before model execution.
        return AsyncIntermediateTensors(
            {k: t[:rows] for k, t in self.transport.persistent.items()},
            comm_postprocess=[wait],
        )

    def close(self):
        # Normal worker shutdown after requests are drained. Release captured
        # graph executable references before aborting raw NCCL communicators.
        torch.cuda.synchronize(self.device)
        self.send_graphs.clear()
        self.recv_graphs.clear()
        for comm in (self.send_comm, self.recv_comm, self.tp_comm):
            if comm is not None:
                comm.destroy()
        self.send_comm = self.recv_comm = self.tp_comm = None
