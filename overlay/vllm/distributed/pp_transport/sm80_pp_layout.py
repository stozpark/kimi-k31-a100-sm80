# SPDX-License-Identifier: Apache-2.0
"""PP wire layout and bitwise packing reference, independently CPU-testable."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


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

