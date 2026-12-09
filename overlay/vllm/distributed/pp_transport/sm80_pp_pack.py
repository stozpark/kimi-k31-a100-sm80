# SPDX-License-Identifier: Apache-2.0
"""Optional one-launch bitwise packing for bounded C1 PP packets.

Use individual pointer arguments (rather than runtime tensor tuples) to
avoid depending on Triton launcher support for nested tensor arguments.
All offsets and per-field tile ranges are compile-time constants.
"""
from vllm.triton_utils import tl, triton

MAX_FIELDS = 16
BLOCK = 256


@triton.jit
def _pack(S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15,
          Packet, Offsets: tl.constexpr, Sizes: tl.constexpr,
          Ends: tl.constexpr, Starts: tl.constexpr,
          N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    sources = (S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15)
    pid = tl.program_id(0)
    for i in tl.static_range(N):
        if (pid >= Starts[i]) & (pid < Starts[i + 1]):
            x = (pid - Starts[i]) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            value = tl.load(sources[i] + x, x < Sizes[i], other=0)
            tl.store(Packet + Offsets[i] + x, value,
                     x < Ends[i] - Offsets[i])


@triton.jit
def _unpack(Packet, Gathered, D0, D1, D2, D3, D4, D5, D6, D7, D8, D9, D10, D11, D12, D13, D14, D15,
            Offsets: tl.constexpr, Sizes: tl.constexpr, Splits: tl.constexpr,
            Starts: tl.constexpr, PacketSize: tl.constexpr, TP: tl.constexpr,
            N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    destinations = (D0, D1, D2, D3, D4, D5, D6, D7, D8, D9, D10, D11, D12, D13, D14, D15)
    pid = tl.program_id(0)
    for i in tl.static_range(N):
        if (pid >= Starts[i]) & (pid < Starts[i + 1]):
            x = (pid - Starts[i]) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            if Splits[i]:
                valid = x < Sizes[i] * TP
                source = (x // Sizes[i]) * PacketSize + Offsets[i] + x % Sizes[i]
                value = tl.load(Gathered + source, valid, other=0)
            else:
                valid = x < Sizes[i]
                value = tl.load(Packet + Offsets[i] + x, valid, other=0)
            tl.store(destinations[i] + x, value, valid)


def tile_starts(lengths):
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + triton.cdiv(n, BLOCK))
    return tuple(starts)


def pad_pointers(tensors, dummy):
    if not 1 <= len(tensors) <= MAX_FIELDS:
        raise ValueError("fused PP supports 1..16 fields")
    return (*tensors, *((dummy,) * (MAX_FIELDS - len(tensors))))


def pack(sources, packet, slots, size):
    offsets = tuple(s.offset for s in slots)
    sizes = tuple(s.nbytes for s in slots)
    ends = offsets[1:] + (size,)
    starts = tile_starts(e - o for e, o in zip(ends, offsets))
    _pack[(starts[-1],)](
        *pad_pointers(sources, packet), packet, offsets, sizes, ends, starts,
        len(slots), BLOCK, num_warps=4,
    )


def unpack(packet, gathered, destinations, slots, size, tp):
    offsets = tuple(s.offset for s in slots)
    sizes = tuple(s.nbytes for s in slots)
    splits = tuple(s.split for s in slots)
    starts = tile_starts(n * tp if split else n for n, split in zip(sizes, splits))
    _unpack[(starts[-1],)](
        packet, packet if gathered is None else gathered,
        *pad_pointers(destinations, packet), offsets, sizes, splits, starts,
        size, tp, len(slots), BLOCK, num_warps=4,
    )
