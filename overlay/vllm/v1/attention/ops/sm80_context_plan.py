# SPDX-License-Identifier: Apache-2.0
"""SM80 live-length plan; no materialized page table or host length read."""
import math

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _plan(Lens, Ends, LocalEnds, Start, ROWS: tl.constexpr,
          NEXT_N: tl.constexpr, CTX_2D: tl.constexpr,
          STRIDE_B: tl.constexpr, STRIDE_N: tl.constexpr,
          CAP: tl.constexpr, ALIGN: tl.constexpr, WORLD: tl.constexpr,
          RANK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    b, n = i // NEXT_N, i % NEXT_N
    if CTX_2D:
        raw = tl.load(Lens + b * STRIDE_B + n * STRIDE_N,
                      i < ROWS, other=0)
    else:
        raw = tl.load(Lens + b * STRIDE_B, i < ROWS, other=0)
        raw = raw - (NEXT_N - 1 - n)
    end = tl.where(i < ROWS, tl.minimum(tl.maximum(raw, 0), CAP), 0)
    maximum = tl.max(end, 0)
    span = ((maximum + WORLD * ALIGN - 1) // (WORLD * ALIGN)) * ALIGN
    start = span * RANK
    local = tl.minimum(tl.maximum(end - start, 0), span)
    tl.store(Ends + i, end, i < ROWS)
    tl.store(LocalEnds + i, local, i < ROWS)
    tl.store(Start, start)


def plan(lens, batch, next_n, cap, page, rank, world):
    """Return global ends, device-scalar token start, effective local ends.

    Shard capacity is fixed externally to ceil(cap / (world * align))*align.
    The dynamic span is <= that capacity. Each start is page/64 aligned.
    Only the unpaired stock scorer may consume this device start.
    """
    rows = batch * next_n
    align = math.lcm(page, 64)
    assert 1 <= rows <= 8 and 0 <= rank < world
    assert lens.is_cuda and lens.dtype == torch.int32
    assert 0 < cap <= 2**31 - world * align and page > 0
    assert ((lens.ndim == 1 and lens.shape == (batch,))
            or (lens.ndim == 2 and lens.shape == (batch, next_n)))
    ends = torch.empty(rows, dtype=torch.int32, device=lens.device)
    local = torch.empty_like(ends)
    start = torch.empty((), dtype=torch.int32, device=lens.device)
    _plan[(1,)](lens, ends, local, start, rows, next_n, lens.ndim == 2,
                 lens.stride(0), lens.stride(1) if lens.ndim == 2 else 0,
                 cap, align, world, rank, triton.next_power_of_2(rows),
                 num_warps=1)
    return ends, start, local
