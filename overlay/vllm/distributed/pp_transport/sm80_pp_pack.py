# SPDX-License-Identifier: Apache-2.0
"""Bitwise packing kernels for bounded C1 PP packets.

One launch for all fields, including alignment padding. Layout and TP
slice decisions are made on the host once per row count.
"""
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(Sources, Packet, Offsets: tl.constexpr,
          Sizes: tl.constexpr, Ends: tl.constexpr,
          N: tl.constexpr, BLOCK: tl.constexpr):
    field = tl.program_id(1)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for i in tl.static_range(N):
        if field == i:
            value = tl.load(Sources[i] + x, x < Sizes[i], other=0)
            tl.store(Packet + Offsets[i] + x, value,
                     x < Ends[i] - Offsets[i])


@triton.jit
def _unpack(Packet, Gathered, Destinations, Offsets: tl.constexpr,
            Sizes: tl.constexpr, Splits: tl.constexpr,
            PacketSize: tl.constexpr, TP: tl.constexpr,
            N: tl.constexpr, BLOCK: tl.constexpr):
    field = tl.program_id(1)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for i in tl.static_range(N):
        if field == i:
            if Splits[i]:
                valid = x < Sizes[i] * TP
                source = (x // Sizes[i]) * PacketSize + Offsets[i] + x % Sizes[i]
                value = tl.load(Gathered + source, valid, other=0)
            else:
                valid = x < Sizes[i]
                value = tl.load(Packet + Offsets[i] + x, valid, other=0)
            tl.store(Destinations[i] + x, value, valid)


def pack(sources, packet, slots, size):
    offsets = tuple(s.offset for s in slots)
    sizes = tuple(s.nbytes for s in slots)
    ends = offsets[1:] + (size,)
    block = 256
    largest = max(e - o for e, o in zip(ends, offsets))
    _pack[(triton.cdiv(largest, block), len(slots))](
        tuple(sources), packet, offsets, sizes, ends, len(slots), block,
        num_warps=4,
    )


def unpack(packet, gathered, destinations, slots, size, tp):
    offsets = tuple(s.offset for s in slots)
    sizes = tuple(s.nbytes for s in slots)
    splits = tuple(s.split for s in slots)
    block = 256
    largest = max(n * tp if split else n for n, split in zip(sizes, splits))
    _unpack[(triton.cdiv(largest, block), len(slots))](
        packet, packet if gathered is None else gathered, tuple(destinations),
        offsets, sizes, splits, size, tp, len(slots), block, num_warps=4,
    )
