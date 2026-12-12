# SPDX-License-Identifier: Apache-2.0
"""Batched IEEE FP32 exact-selection threshold for SM80 prefill."""
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.sm80_context_merge_fused import _order, _is_nan


@triton.jit
def threshold(Score, Ends, Ids, Pivot, Bad,
              WIDTH: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    raw_n = tl.load(Ends + row)
    n = tl.minimum(tl.maximum(raw_n, 0), WIDTH)
    i = tl.arange(0, K)
    ids = tl.load(Ids + row * K + i)
    valid = (ids >= 0) & (ids < n)
    raw = tl.load(Score.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * WIDTH + ids,
                  mask=valid, other=0)
    order = _order(raw)
    cutoff = tl.min(tl.where(valid, order, 0xFFFFFFFF).to(tl.uint32), 0)
    pivot_bits = cutoff ^ tl.where((cutoff & 0x80000000) != 0,
                                   0x80000000, 0xFFFFFFFF).to(tl.uint32)
    pivot_bits = tl.where(n == 0, 0xFF800000, pivot_bits).to(tl.uint32)
    ordered = tl.sort(ids, descending=False)
    prev = tl.gather(ordered, tl.maximum(i - 1, 0), 0)
    duplicate = (i > 0) & (ordered >= 0) & (ordered == prev)
    malformed = (ids < -1) | (ids >= n) | (valid & _is_nan(raw))
    bad = ((raw_n != n) | (tl.sum(valid.to(tl.int32), 0) != tl.minimum(n, K))
           | (tl.sum(duplicate.to(tl.int32), 0) != 0)
           | (tl.sum(malformed.to(tl.int32), 0) != 0))
    tl.store(Pivot.to(tl.pointer_type(tl.uint32)) + row, pivot_bits)
    tl.store(Bad + row, bad)

# Separate prefill-only implementation. Preserve the static threshold above
# and the shared decode certificate kernels as a reference and stable path.
@triton.jit(do_not_specialize=["width"])
def threshold_dynamic(Score, Ends, Ids, Pivot, Bad,
              width, K: tl.constexpr):
    row = tl.program_id(0)
    raw_n = tl.load(Ends + row)
    n = tl.minimum(tl.maximum(raw_n, 0), width)
    i = tl.arange(0, K)
    ids = tl.load(Ids + row * K + i)
    valid = (ids >= 0) & (ids < n)
    raw = tl.load(Score.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * width + ids,
                  mask=valid, other=0)
    order = _order(raw)
    cutoff = tl.min(tl.where(valid, order, 0xFFFFFFFF).to(tl.uint32), 0)
    pivot_bits = cutoff ^ tl.where((cutoff & 0x80000000) != 0,
                                   0x80000000, 0xFFFFFFFF).to(tl.uint32)
    pivot_bits = tl.where(n == 0, 0xFF800000, pivot_bits).to(tl.uint32)
    ordered = tl.sort(ids, descending=False)
    prev = tl.gather(ordered, tl.maximum(i - 1, 0), 0)
    duplicate = (i > 0) & (ordered >= 0) & (ordered == prev)
    malformed = (ids < -1) | (ids >= n) | (valid & _is_nan(raw))
    bad = ((raw_n != n) | (tl.sum(valid.to(tl.int32), 0) != tl.minimum(n, K))
           | (tl.sum(duplicate.to(tl.int32), 0) != 0)
           | (tl.sum(malformed.to(tl.int32), 0) != 0))
    tl.store(Pivot.to(tl.pointer_type(tl.uint32)) + row, pivot_bits)
    tl.store(Bad + row, bad)


@triton.jit(do_not_specialize=["width", "tiles"])
def _scan_dynamic(Score, Ends, Pivot, Ids, Partial,
                  width, tiles, K: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    n = tl.minimum(tl.maximum(tl.load(Ends + row), 0), width)
    pivot = tl.load(Pivot.to(tl.pointer_type(tl.int32)) + row)
    scores = Score.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * width
    ge = tl.full((), 0, tl.int32)
    nan = tl.full((), 0, tl.int32)
    selected_ge = tl.full((), 0, tl.int32)
    if tile * BLOCK < n:
        i = tile * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        bits = tl.load(scores + i, valid, other=0)
        is_nan = _is_nan(bits)
        ge = tl.sum((valid & ~is_nan & ~_is_nan(pivot)
                     & (_order(bits) >= _order(pivot))).to(tl.int32), 0)
        nan = tl.sum((valid & is_nan).to(tl.int32), 0)
    if tile == 0:
        j = tl.arange(0, K)
        offsets = tl.load(Ids + row.to(tl.int64) * K + j)
        owned = (offsets >= 0) & (offsets < n)
        actual = tl.load(scores + offsets, owned, other=0)
        selected_ge = tl.sum((owned & ~_is_nan(actual) & ~_is_nan(pivot)
                              & (_order(actual) >= _order(pivot))).to(tl.int32), 0)
    base = (row.to(tl.int64) * tiles + tile) * 3
    tl.store(Partial + base, ge)
    tl.store(Partial + base + 1, nan)
    tl.store(Partial + base + 2, selected_ge)


@triton.jit(do_not_specialize=["tiles"])
def _finish_dynamic(Partial, Ends, Bad, Flags, tiles,
                    K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    src = (row.to(tl.int64) * tiles + i) * 3
    ge = tl.sum(tl.load(Partial + src, i < tiles, other=0), 0)
    nan = tl.sum(tl.load(Partial + src + 1, i < tiles, other=0), 0)
    selected_ge = tl.sum(tl.load(Partial + src + 2, i < tiles, other=0), 0)
    n = tl.load(Ends + row)
    bad = tl.load(Bad + row)
    # Identical to the original Python predicate on local_certificate counts.
    reject = bad | (nan != 0) | ((n > K) & ((ge != K) | (selected_ge != K)))
    tl.store(Flags + row, reject)


def dynamic_certificate(scores, ends, ids):
    """Same strict flags; width/tile count are runtime scalar arguments.

    Only the final reduction's power-of-two tile bucket is specialized.
    No width padding, no approximate rank and no change to the decode path.
    """
    import torch
    rows, width = scores.shape
    k = ids.shape[1]
    assert rows > 0 and 0 < width < 2**30
    assert scores.dtype == torch.float32 and ids.dtype == ends.dtype == torch.int32
    assert scores.is_contiguous() and ids.is_contiguous() and ends.is_contiguous()
    assert ids.shape == (rows,2048) and ends.shape == (rows,)
    assert scores.is_cuda and scores.device == ids.device == ends.device
    block = 4096
    tiles = triton.cdiv(width, block)
    pivot = torch.empty(rows, dtype=torch.float32, device=scores.device)
    bad = torch.empty(rows, dtype=torch.bool, device=scores.device)
    partial = torch.empty((rows,tiles,3), dtype=torch.int32, device=scores.device)
    flags = torch.empty_like(bad)
    threshold_dynamic[(rows,)](scores, ends, ids, pivot, bad, width,k,num_warps=4)
    _scan_dynamic[(rows,tiles)](scores,ends,pivot,ids,partial,width,tiles,k,block,num_warps=4)
    _finish_dynamic[(rows,)](partial,ends,bad,flags,tiles,k,
                            triton.next_power_of_2(tiles),num_warps=4)
    return flags


@triton.jit(do_not_specialize=["width", "tiles"])
def _scan_compact(Score, Ends, Pivot, Bad, Partial,
                  width, tiles, K: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    n = tl.minimum(tl.maximum(tl.load(Ends + row), 0), width)
    bad = tl.load(Bad + row)
    count = tl.full((), 0, tl.int32)
    # A good threshold has min(n,K) unique, in-range, non-NaN ids.
    # If n <= K they cover the entire row; if bad, finish already rejects.
    if not bad and n > K and tile * BLOCK < n:
        pivot = tl.load(Pivot.to(tl.pointer_type(tl.int32)) + row)
        i = tile * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        bits = tl.load(Score.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * width + i,
                       valid, other=0)
        is_nan = _is_nan(bits)
        ge = (valid & ~is_nan & ~_is_nan(pivot) &
              (_order(bits) >= _order(pivot))).to(tl.int32)
        # One reduction: each NaN contributes -(BLOCK+1), so any NaN
        # makes this tile negative irrespective of all other contributions.
        signed_count = tl.sum(tl.where(valid & is_nan, -(BLOCK + 1), ge).to(tl.int32), 0)
        # For a bad tile, dominate the entire row's possible positive count.
        count = tl.where(signed_count < 0, -(width + 1), signed_count).to(tl.int32)
    tl.store(Partial + row.to(tl.int64) * tiles + tile, count)


@triton.jit(do_not_specialize=["tiles"])
def _finish_compact(Partial, Ends, Bad, Flags, tiles,
                    K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    src = row.to(tl.int64) * tiles + i
    # Widen before reducing: width < 2**30, tiles <= 2**18,
    # so even all-NaN tiles fit signed int64. Any NaN makes total < 0.
    total = tl.sum(tl.load(Partial + src, i < tiles, other=0).to(tl.int64), 0)
    n = tl.load(Ends + row)
    bad = tl.load(Bad + row)
    tl.store(Flags + row, bad | ((n > K) & (total != K)))


def compact_certificate(scores, ends, ids):
    """Exact dynamic threshold with one signed statistic per score tile.

    No change to threshold, ids, scores, ordering or fallback. Independent
    prefill experiment; retains the original dynamic path as A/B control.
    """
    import torch
    rows, width = scores.shape
    k = ids.shape[1]
    assert rows > 0 and 0 < width < 2**30
    assert scores.dtype == torch.float32 and ids.dtype == ends.dtype == torch.int32
    assert scores.is_contiguous() and ids.is_contiguous() and ends.is_contiguous()
    assert ids.shape == (rows,2048) and ends.shape == (rows,)
    assert scores.is_cuda and scores.device == ids.device == ends.device
    block = 4096
    tiles = triton.cdiv(width, block)
    pivot = torch.empty(rows, dtype=torch.float32, device=scores.device)
    bad = torch.empty(rows, dtype=torch.bool, device=scores.device)
    partial = torch.empty((rows,tiles), dtype=torch.int32, device=scores.device)
    flags = torch.empty_like(bad)
    threshold_dynamic[(rows,)](scores, ends, ids, pivot, bad, width,k,num_warps=4)
    _scan_compact[(rows,tiles)](scores,ends,pivot,bad,partial,width,tiles,k,block,num_warps=4)
    _finish_compact[(rows,)](partial,ends,bad,flags,tiles,k,
                            triton.next_power_of_2(tiles),num_warps=4)
    return flags
