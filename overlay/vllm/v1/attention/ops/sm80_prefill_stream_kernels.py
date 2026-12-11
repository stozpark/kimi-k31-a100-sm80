# SPDX-License-Identifier: Apache-2.0
"""Pack one FP32 score segment into ordered int64 keys without temporaries."""
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.sm80_context_merge_fused import _order, _is_nan


@triton.jit(do_not_specialize=["offset"])
def _pack_stream(Scores, Lengths, Keys, Bad,
                 WIDTH: tl.constexpr, offset,
                 ID_BITS: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    pos = tile*BLOCK + tl.arange(0, BLOCK)
    live = (pos < WIDTH) & (pos < tl.load(Lengths + row))
    addr = row.to(tl.int64)*WIDTH + pos
    raw = tl.load(Scores.to(tl.pointer_type(tl.int32)) + addr, mask=live, other=0)
    nan = _is_nan(raw)
    key = (_order(raw).to(tl.int64) << ID_BITS) | (pos.to(tl.int64) + offset)
    tl.store(Keys + addr, tl.where(live & ~nan, key, 0), mask=pos < WIDTH)
    tl.store(Bad + row*TILES + tile, tl.sum((live & nan).to(tl.int32), 0) != 0)


def pack(scores, lengths, offset, id_bits):
    rows, width = scores.shape
    assert scores.dtype == torch.float32 and lengths.dtype == torch.int32
    assert scores.is_contiguous() and lengths.is_contiguous()
    assert lengths.shape == (rows,) and lengths.device == scores.device
    assert 1 <= id_bits <= 30 and 0 <= offset and offset+width <= 1 << id_bits
    block = 1024
    tiles = triton.cdiv(width, block)
    keys = torch.empty((rows,width), dtype=torch.int64, device=scores.device)
    flags = torch.empty((rows,tiles), dtype=torch.bool, device=scores.device)
    _pack_stream[(rows,tiles)](scores, lengths, keys, flags, width, offset,
                               id_bits, tiles, block, num_warps=4)
    return keys, flags.any(dim=1)


@triton.jit
def _count_keys(Keys, Values, Partial, WIDTH: tl.constexpr,
                N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    keys = tl.load(Keys + row.to(tl.int64)*WIDTH + i, i < WIDTH, other=0)
    cutoff = tl.load(Values + row.to(tl.int64)*N + N-1)
    live = (i < WIDTH) & (keys > 0)
    base = (row.to(tl.int64)*TILES + tile)*2
    tl.store(Partial + base, tl.sum(live.to(tl.int32), 0))
    tl.store(Partial + base+1, tl.sum((live & (keys >= cutoff)).to(tl.int32), 0))


@triton.jit
def _check_frontier(Keys, Values, Indices, Partial, Bad,
                    WIDTH: tl.constexpr, N: tl.constexpr, TILES: tl.constexpr,
                    COUNT_BLOCK: tl.constexpr, SELECT_BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, COUNT_BLOCK)
    base = (row*TILES + tile)*2
    count = tl.sum(tl.load(Partial+base, tile<TILES, other=0), 0)
    ge = tl.sum(tl.load(Partial+base+1, tile<TILES, other=0), 0)
    want = tl.minimum(count, N)
    i = tl.arange(0, SELECT_BLOCK)
    values = tl.load(Values+row*N+i, i<N, other=0)
    prev = tl.load(Values+row*N+i-1, (i>0)&(i<N), other=0)
    idx = tl.load(Indices+row*N+i, i<N, other=-1)
    valid = (i<N)&(idx>=0)&(idx<WIDTH)
    actual = tl.load(Keys+row*WIDTH+idx, valid, other=0)
    malformed = (i<N)&(~valid | (actual!=values) | (values<0))
    unordered = (i>0)&(i<N)&((prev<values)|((values>0)&(values==prev)))
    positive = tl.sum(((i<N)&(values>0)).to(tl.int32), 0)
    bad = ((ge!=want)|(positive!=want)|
           (tl.sum((malformed|unordered).to(tl.int32),0)!=0))
    tl.store(Bad+row,bad)


def certify_keys(keys, values, indices):
    """Independent full input scan plus selected-key/source/uniqueness checks."""
    rows, width = keys.shape
    n = values.shape[1]
    assert keys.dtype == values.dtype == indices.dtype == torch.int64
    assert keys.is_contiguous() and values.is_contiguous() and indices.is_contiguous()
    assert values.shape == indices.shape == (rows,n) and 0 < n <= width
    assert keys.device == values.device == indices.device
    tiles = triton.cdiv(width, 4096)
    partial = torch.empty((rows,tiles,2), dtype=torch.int32, device=keys.device)
    bad = torch.empty(rows, dtype=torch.bool, device=keys.device)
    _count_keys[(rows,tiles)](keys, values, partial, width,n,tiles,4096,num_warps=4)
    _check_frontier[(rows,)](keys, values, indices, partial, bad, width,n,tiles,
                             triton.next_power_of_2(tiles),
                             triton.next_power_of_2(n), num_warps=4)
    return bad
