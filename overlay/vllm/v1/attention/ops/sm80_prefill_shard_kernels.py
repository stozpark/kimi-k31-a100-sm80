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
