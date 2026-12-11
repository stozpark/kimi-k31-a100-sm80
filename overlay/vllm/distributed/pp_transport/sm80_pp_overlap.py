# SPDX-License-Identifier: Apache-2.0
"""Experimental eager PP prefill: immutable wire snapshots and side-stream P2P.

No model forwards, scheduler steps, or recurrent-state updates are reordered.
NCCL host launch ordering remains a deployment qualification requirement.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from vllm.distributed.pp_transport.sm80_pp_layout import (
    packet_layout, pack_packet, unpack_packet,
)


def wire_capacity(fields, max_rows, tp):
    """Maximum packet bytes for all row counts in [1, max_rows].

    Splitting and alignment are monotone within each residue class modulo TP.
    Test only the largest row count in each class, including unsplit cases.
    """
    if max_rows < 1 or tp < 1 or not fields:
        raise ValueError("invalid wire capacity")
    return max(packet_layout(fields, n, tp)[1]
               for n in range(max(1, max_rows-tp+1), max_rows+1))


def eligible_rows(scheduler_output, max_rows):
    rows = scheduler_output.total_num_scheduled_tokens
    scheduled = scheduler_output.num_scheduled_tokens
    return (9 <= rows <= max_rows and len(scheduled) == 1
            and next(iter(scheduled.values())) == rows
            and not any(scheduler_output.scheduled_spec_decode_tokens.values()))


class SendRing:
    """Two immutable wire slots; protect each slot until its send completes.

    All pack and reuse waits are issued on the same producer stream.
    A drain enqueues dependencies, not a device-wide host synchronization.
    """
    def __init__(self, packets, events):
        if len(packets) != 2 or len(events) != 2:
            raise ValueError("two PP send slots required")
        self.packets = packets
        self.events = events
        self.busy = [False, False]
        self.next = 0
        self.reserved = None
        self.producer = None

    def _check_stream(self, main):
        sid = main.cuda_stream
        if self.producer is None:
            self.producer = sid
        if sid != self.producer:
            raise RuntimeError("PP overlap producer stream changed")

    def reserve(self, main):
        self._check_stream(main)
        if self.reserved is not None:
            raise RuntimeError("uncommitted PP wire slot")
        index = self.next
        if self.busy[index]:
            main.wait_event(self.events[index])
        self.reserved = index
        return index, self.packets[index]

    def commit(self, index, send_stream):
        if index != self.reserved or index != self.next:
            raise RuntimeError("invalid PP wire slot commit")
        self.events[index].record(send_stream)
        self.busy[index] = True
        self.reserved = None
        self.next = (index+1)%2

    def drain(self, main):
        self._check_stream(main)
        if self.reserved is not None:
            raise RuntimeError("cannot drain uncommitted PP wire slot")
        for i in range(2):
            if self.busy[i]:
                main.wait_event(self.events[i])
                self.busy[i] = False


class OverlapPP:
    """One raw NCCL communicator per directed PP edge/TP lane.

    The sender packs on the model stream before launching the send on a
    side stream. The model may reuse its original tensors immediately after
    packing. Receivers lazily wait for the receive and reconstruct on the
    model stream using the ordinary TP process group. The scheduler and
    PP sampled-token protocol are unchanged.
    """
    @torch.inference_mode()
    def __init__(self, transport, device):
        from vllm import envs
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
        from vllm.distributed.parallel_state import get_world_group

        self.transport = transport
        self.device = device
        pp, tp = transport.pp, transport.tp
        world = get_world_group()
        cpu = world.cpu_group
        stage = pp.rank_in_group
        self.send_comm = self.recv_comm = None
        self.ring = None
        self.recv_packet = self.gathered = None
        self.recv_pending = False
        self.recv_main = None
        self.send_stream = torch.cuda.Stream(device=device)
        self.recv_stream = torch.cuda.Stream(device=device)
        self.recv_done = torch.cuda.Event()
        reason, outgoing_id = None, None
        try:
            if envs.VLLM_DISABLE_PYNCCL:
                raise RuntimeError("VLLM_DISABLE_PYNCCL is set")
            if (os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1"
                    or os.environ.get("NCCL_LAUNCH_RACE_FATAL", "1") != "1"):
                raise RuntimeError("require NCCL implicit host launch ordering and race detection")
            cuda = tuple(int(x) for x in torch.version.cuda.split(".")[:2])
            if cuda < (12, 3):
                raise RuntimeError("require CUDA >=12.3 for overlapping NCCL launches")
            lib = NCCLLibrary()
            raw = lib.ncclGetRawVersion()
            torch_nccl = tuple(torch.cuda.nccl.version()[:3])
            if raw < 22600 or torch_nccl[:2] < (2,26):
                raise RuntimeError("require both raw and PyTorch NCCL >=2.26")
            if (raw//10000, (raw//100)%100, raw%100) != torch_nccl:
                raise RuntimeError("raw/PyTorch NCCL version mismatch")
            # Multiple copies of libnccl may not share implicit launch-order
            # state. Refuse that layout rather than relying on cross-library
            # ordering. A single mapping is necessary, not a proof of safety.
            with open("/proc/self/maps", encoding="utf-8") as maps:
                nccl_files = {tuple(line.split()[3:5]) for line in maps
                              if "/libnccl.so" in line and len(line.split()) >= 6}
            if len(nccl_files) != 1:
                raise RuntimeError("require one mapped shared libnccl instance")
            if transport.send_edge is not None:
                cap = wire_capacity(transport.send_edge.fields, transport.max_rows, tp.world_size)
                self.ring = SendRing(
                    [torch.empty(cap,dtype=torch.uint8,device=device) for _ in range(2)],
                    [torch.cuda.Event() for _ in range(2)])
                uid = lib.ncclGetUniqueId()
                outgoing_id = bytes(int(x)&255 for x in uid.internal)
            if transport.recv_edge is not None:
                cap = wire_capacity(transport.recv_edge.fields,transport.max_rows,tp.world_size)
                self.recv_packet = torch.empty(cap,dtype=torch.uint8,device=device)
                self.gathered = torch.empty(tp.world_size*cap,dtype=torch.uint8,device=device)
        except Exception as exc:
            reason = repr(exc)
        failures = [None]*world.world_size
        dist.all_gather_object(failures, reason, group=cpu)
        if any(failures):
            raise RuntimeError("PP overlap prerequisites/allocation failed: "+repr(failures))

        ids = [None]*pp.world_size
        dist.all_gather_object(ids,outgoing_id,group=pp.cpu_group)
        for edge in range(pp.world_size-1):
            if stage in (edge,edge+1):
                comm = PyNcclCommunicator.from_unique_id_bytes(
                    ids[edge],rank=stage-edge,world_size=2,device=device)
                if comm.disabled:
                    raise RuntimeError("raw NCCL PP overlap communicator disabled")
                if stage == edge:
                    self.send_comm = comm
                else:
                    self.recv_comm = comm
            dist.barrier(group=cpu)

        # Startup wire check on the actual communicators, with a small and
        # maximum-width variable-size packet. Do not use model-owned buffers.
        for edge in range(pp.world_size-1):
            for rows in (9,transport.max_rows):
                ok = True
                if stage == edge:
                    _, size = packet_layout(transport.send_edge.fields,rows,tp.world_size)
                    packet = self.ring.packets[0][:size]
                    packet.fill_(19+edge)
                    self.send_comm.send(packet,dst=1)
                elif stage == edge+1:
                    _, size = packet_layout(transport.recv_edge.fields,rows,tp.world_size)
                    packet = self.recv_packet[:size]
                    self.recv_comm.recv(packet,src=0)
                torch.cuda.synchronize(device)
                if stage == edge+1:
                    ok = bool((packet == 19+edge).all())
                checks = [None]*world.world_size
                dist.all_gather_object(checks,ok,group=cpu)
                if not all(checks):
                    raise RuntimeError(f"PP overlap wire check failed edge={edge}, rows={rows}")

    def send(self, tensors, rows):
        main = torch.cuda.current_stream(self.device)
        tp = self.transport.tp
        slots,size = packet_layout(self.transport.send_edge.fields,rows,tp.world_size)
        index,buffer = self.ring.reserve(main)
        packet = buffer[:size]
        if packet.numel() != size:
            raise RuntimeError("PP overlap packet capacity exceeded")
        # Preserve exactly the stock flatten/TP shard bytes. Packing must
        # finish before the source tensors are overwritten by a later forward.
        pack_packet(tensors,packet,slots,size,tp.world_size,tp.rank_in_group,False)
        self.send_stream.wait_stream(main)
        with torch.cuda.stream(self.send_stream):
            self.send_comm.send(packet,dst=1,stream=self.send_stream)
            self.ring.commit(index,self.send_stream)

    def recv(self, rows):
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        main = torch.cuda.current_stream(self.device)
        if self.recv_main is None:
            self.recv_main = main.cuda_stream
        if self.recv_main != main.cuda_stream or self.recv_pending:
            raise RuntimeError("PP overlap receiver stream changed or prior recv not consumed")
        tp = self.transport.tp
        slots,size = packet_layout(self.transport.recv_edge.fields,rows,tp.world_size)
        packet = self.recv_packet[:size]
        if packet.numel() != size:
            raise RuntimeError("PP overlap receive capacity exceeded")
        out = {k:t[:rows] for k,t in self.transport.persistent.items()}
        self.recv_pending = True
        # Prior unpack and all reads of persistent input are ordered before
        # reuse. Incoming wire traffic can overlap model input preparation.
        self.recv_stream.wait_stream(main)
        with torch.cuda.stream(self.recv_stream):
            self.recv_comm.recv(packet,src=0,stream=self.recv_stream)
            self.recv_done.record(self.recv_stream)

        def finish():
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != self.recv_main or not self.recv_pending:
                raise RuntimeError("PP overlap lazy receive consumed on wrong stream")
            current.wait_event(self.recv_done)
            gathered = None
            if any(s.split for s in slots):
                gathered = self.gathered[:tp.world_size*size]
                dist.all_gather_into_tensor(gathered,packet,group=tp.device_group)
            unpack_packet(packet,gathered,out,slots,size,tp.world_size,False)
            self.recv_pending = False

        return AsyncIntermediateTensors(out,comm_postprocess=[finish])

    def drain(self):
        if self.recv_pending:
            raise RuntimeError("PP overlap transition with unconsumed receive")
        if self.ring is not None:
            self.ring.drain(torch.cuda.current_stream(self.device))

    def close(self):
        self.drain()
        torch.cuda.synchronize(self.device)
        for comm in (self.send_comm,self.recv_comm):
            if comm is not None:
                comm.destroy()
        self.send_comm = self.recv_comm = None
