# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM80 candidate exchange: exact FP32 ordering, tiled certificate.

No changes to the scorer, score precision, K, or ambiguous-cutoff fallback.
All shapes are static under CUDA graphs. GPU qualification is mandatory.
"""
import torch

from vllm.triton_utils import tl, triton

_SCAN = 4096
_KEY_TILE = 1024


@triton.jit
def _order(bits):
    # Float32 numerical order as unsigned integer order, including subnormals.
    # Signed zeros compare equal. NaNs are handled by the caller.
    u = bits.to(tl.uint32, bitcast=True)
    u = tl.where((u & 0x7FFFFFFF) == 0, 0, u).to(tl.uint32)
    return u ^ tl.where((u & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)


@triton.jit
def _is_nan(bits):
    return (bits.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _pack(Score, Ends, Indices, Packet, StartPtr, LocalEnds,
          WIDTH: tl.constexpr, START: tl.constexpr, K: tl.constexpr,
          DYNAMIC_START: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, K)
    if DYNAMIC_START:
        start = tl.load(StartPtr)
        n = tl.minimum(tl.maximum(tl.load(LocalEnds + row), 0), WIDTH)
    else:
        start = START
        n = tl.minimum(tl.maximum(tl.load(Ends + row) - START, 0), WIDTH)
    idx = tl.where(n <= K, i, tl.load(Indices + row * K + i))
    valid = (idx >= 0) & (idx < n)
    # Read the original bits, not a converted or recomputed value.
    raw = tl.load(Score.to(tl.pointer_type(tl.int32)) + row * WIDTH + idx,
                  mask=valid, other=-8388608)
    pos = (row * K + i) * 2
    tl.store(Packet + pos, tl.where(valid, idx + start, -1))
    tl.store(Packet + pos + 1, raw)


@triton.jit
def _make_keys(Packet, Ends, Keys, ROWS: tl.constexpr, K: tl.constexpr,
               SLOTS: tl.constexpr, SLOT_BITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = ((slot // K * ROWS + row) * K + slot % K) * 2
    ids = tl.load(Packet + pos, slot < SLOTS, other=-1)
    bits = tl.load(Packet + pos + 1, slot < SLOTS, other=-8388608)
    end = tl.load(Ends + row)
    valid = (ids >= 0) & (ids < end) & ~_is_nan(bits)
    order = tl.where(valid, _order(bits), 0).to(tl.int64)
    # Every slot has a unique key. The low bits only resolve tentative ties;
    # the certificate rejects ambiguity in the true global FP32 cutoff.
    key = (order << SLOT_BITS) | ((1 << SLOT_BITS) - 1 - slot.to(tl.int64))
    tl.store(Keys + row * SLOTS + slot, key, slot < SLOTS)


@triton.jit
def _finish_keys(Packet, Ends, TopKeys, Selected, Pivot, Bad,
                 ROWS: tl.constexpr, K: tl.constexpr, SLOT_BITS: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, K)
    keys = tl.load(TopKeys + row * K + i)
    order = (keys >> SLOT_BITS).to(tl.uint32)
    slot = (((1 << SLOT_BITS) - 1) - (keys & ((1 << SLOT_BITS) - 1))).to(tl.int32)
    pos = ((slot // K * ROWS + row) * K + slot % K) * 2
    ids = tl.load(Packet + pos, mask=order != 0, other=-1)
    end = tl.load(Ends + row)
    ids = tl.sort(ids, descending=False)
    prev = tl.gather(ids, tl.maximum(i - 1, 0), 0)
    bad = tl.sum(((ids < 0) | (ids >= end) | ((i > 0) & (ids == prev))).to(tl.int32), 0) != 0
    pivot = tl.min(order, 0)
    raw = pivot ^ tl.where((pivot & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF).to(tl.uint32)
    raw = tl.where(pivot == 0, 0xFF800000, raw).to(tl.uint32)
    short = end <= K
    tl.store(Selected + row * K + i, tl.where(short, tl.where(i < end, i, -1), ids))
    tl.store(Pivot + row, raw.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True))
    tl.store(Bad + row, bad & ~short)


@triton.jit
def _scan(Score, Ends, Pivot, Selected, Partial, StartPtr, LocalEnds,
          WIDTH: tl.constexpr, START: tl.constexpr, K: tl.constexpr,
          TILES: tl.constexpr, BLOCK: tl.constexpr, DYNAMIC_START: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    if DYNAMIC_START:
        start = tl.load(StartPtr)
        n = tl.minimum(tl.maximum(tl.load(LocalEnds + row), 0), WIDTH)
    else:
        start = START
        n = tl.minimum(tl.maximum(tl.load(Ends + row) - START, 0), WIDTH)
    pivot = tl.load(Pivot.to(tl.pointer_type(tl.int32)) + row)
    scores = Score.to(tl.pointer_type(tl.int32)) + row * WIDTH
    ge = tl.full((), 0, tl.int32)
    nan = tl.full((), 0, tl.int32)
    selected_ge = tl.full((), 0, tl.int32)
    # Skip all tiles beyond the actual live context, not just mask their loads.
    if tile * BLOCK < n:
        i = tile * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        bits = tl.load(scores + i, valid, other=0)
        is_nan = _is_nan(bits)
        ge = tl.sum((valid & ~is_nan & ~_is_nan(pivot) & (_order(bits) >= _order(pivot))).to(tl.int32), 0)
        nan = tl.sum((valid & is_nan).to(tl.int32), 0)
    if tile == 0:
        j = tl.arange(0, K)
        offsets = tl.load(Selected + row * K + j) - start
        owned = (offsets >= 0) & (offsets < n)
        actual = tl.load(scores + offsets, owned, other=0)
        selected_ge = tl.sum((owned & ~_is_nan(actual) & ~_is_nan(pivot) & (_order(actual) >= _order(pivot))).to(tl.int32), 0)
    base = (row * TILES + tile) * 3
    tl.store(Partial + base, ge)
    tl.store(Partial + base + 1, nan)
    tl.store(Partial + base + 2, selected_ge)


@triton.jit
def _finish_certificate(Partial, Ends, Pivot, Bad, Counts,
                        TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    src = (row * TILES + i) * 3
    dst = Counts + row * 8
    tl.store(dst, tl.sum(tl.load(Partial + src, i < TILES, other=0), 0))
    tl.store(dst + 1, tl.sum(tl.load(Partial + src + 1, i < TILES, other=0), 0))
    tl.store(dst + 2, tl.sum(tl.load(Partial + src + 2, i < TILES, other=0), 0))
    tl.store(dst + 3, tl.load(Pivot.to(tl.pointer_type(tl.int32)) + row))
    tl.store(dst + 4, tl.load(Ends + row))
    tl.store(dst + 5, tl.load(Bad + row).to(tl.int32))
    tl.store(dst + 6, 0)
    tl.store(dst + 7, 0)


@triton.jit
def _consensus(Counts, Ends, Bad, Out, ROWS: tl.constexpr, WORLD: tl.constexpr,
               K: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = i < ROWS
    pivot = tl.load(Counts + i * 8 + 3, valid, other=0)
    ends = tl.load(Ends + i, valid, other=0)
    ge = tl.full((BLOCK,), 0, tl.int32)
    nan = tl.full((BLOCK,), 0, tl.int32)
    selected = tl.full((BLOCK,), 0, tl.int32)
    same_pivot = tl.full((BLOCK,), True, tl.int1)
    same_end = tl.full((BLOCK,), True, tl.int1)
    bad = tl.load(Bad + i, valid, other=0).to(tl.int1)
    for r in tl.static_range(WORLD):
        base = Counts + (r * ROWS + i) * 8
        ge += tl.load(base, valid, other=0)
        nan += tl.load(base + 1, valid, other=0)
        selected += tl.load(base + 2, valid, other=0)
        same_pivot &= tl.load(base + 3, valid, other=0) == pivot
        same_end &= tl.load(base + 4, valid, other=0) == ends
        bad |= tl.load(base + 5, valid, other=0) != 0
    reject = ~same_end | (nan != 0) | ((ends > K) & (~same_pivot | bad | (ge != K) | (selected != K)))
    tl.store(Out, tl.sum((valid & reject).to(tl.int32), 0) != 0)


def _start_args(ends, start, local_ends):
    """Use device offset/local lengths together, or the legacy static offset."""
    if local_ends is None:
        assert isinstance(start, int) and start >= 0
        return ends, ends, start, False
    assert isinstance(start, torch.Tensor) and start.ndim == 0
    assert start.device == local_ends.device == ends.device
    assert start.dtype == local_ends.dtype == torch.int32
    assert local_ends.shape == ends.shape and local_ends.is_contiguous()
    return start, local_ends, 0, True


def pack_indices(scores, ends, start, indices, *, local_ends=None):
    rows, width = scores.shape
    k = indices.shape[1]
    assert scores.is_contiguous() and ends.is_contiguous() and indices.is_contiguous()
    assert scores.dtype == torch.float32 and ends.dtype == indices.dtype == torch.int32
    assert indices.shape == (rows, k) and ends.shape == (rows,) and k == 2048
    packet = torch.empty((rows, k, 2), dtype=torch.int32, device=scores.device)
    start_ptr, lengths, static_start, dynamic = _start_args(ends, start, local_ends)
    _pack[(rows,)](scores, ends, indices, packet, start_ptr, lengths,
                   width, static_start, k, dynamic, num_warps=4)
    return packet


def merge_packets(gathered, ends, world, k):
    rows, slots = ends.numel(), world * k
    assert world == 8 and k == 2048 and 1 <= rows <= 8
    assert gathered.shape == (world * rows, k, 2) and gathered.is_contiguous()
    assert gathered.dtype == ends.dtype == torch.int32 and ends.is_contiguous()
    slot_bits = (slots - 1).bit_length()
    keys = torch.empty((rows, slots), dtype=torch.int64, device=ends.device)
    _make_keys[(rows, triton.cdiv(slots, _KEY_TILE))](gathered, ends, keys, rows, k, slots, slot_bits, _KEY_TILE, num_warps=4)
    top_keys = keys.topk(k, dim=1, sorted=False).values.contiguous()
    ids = torch.empty((rows, k), dtype=torch.int32, device=ends.device)
    pivot = torch.empty(rows, dtype=torch.float32, device=ends.device)
    bad = torch.empty(rows, dtype=torch.bool, device=ends.device)
    _finish_keys[(rows,)](gathered, ends, top_keys, ids, pivot, bad, rows, k, slot_bits, num_warps=4)
    return ids, pivot, bad


def local_certificate(scores, ends, start, pivot, selected, bad, *, local_ends=None):
    rows, width = scores.shape
    k = selected.shape[1]
    assert scores.is_contiguous() and ends.is_contiguous() and selected.is_contiguous()
    assert pivot.is_contiguous() and bad.is_contiguous() and k == 2048
    assert scores.dtype == pivot.dtype == torch.float32 and ends.dtype == selected.dtype == torch.int32
    assert bad.dtype == torch.bool and ends.shape == pivot.shape == bad.shape == (rows,)
    assert selected.shape == (rows, k)
    tiles = triton.cdiv(width, _SCAN)
    partial = torch.empty((rows, tiles, 3), dtype=torch.int32, device=scores.device)
    counts = torch.empty((rows, 8), dtype=torch.int32, device=scores.device)
    start_ptr, lengths, static_start, dynamic = _start_args(ends, start, local_ends)
    _scan[(rows, tiles)](scores, ends, pivot, selected, partial, start_ptr,
                         lengths, width, static_start, k, tiles, _SCAN, dynamic,
                         num_warps=4)
    _finish_certificate[(rows,)](partial, ends, pivot, bad, counts, tiles, triton.next_power_of_2(tiles), num_warps=4)
    return counts


def needs_stock(gathered_counts, ends, world, k, bad):
    rows = ends.numel()
    assert world == 8 and k == 2048 and 1 <= rows <= 8
    assert gathered_counts.shape == (world * rows, 8) and gathered_counts.is_contiguous()
    assert gathered_counts.dtype == ends.dtype == torch.int32 and bad.dtype == torch.bool
    assert ends.is_contiguous() and bad.is_contiguous()
    out = torch.empty((), dtype=torch.bool, device=ends.device)
    _consensus[(1,)](gathered_counts, ends, bad, out, rows, world, k, triton.next_power_of_2(rows), num_warps=4)
    return out
