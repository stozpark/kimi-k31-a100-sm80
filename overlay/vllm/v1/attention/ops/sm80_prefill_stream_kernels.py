# SPDX-License-Identifier: Apache-2.0
"""Pack one FP32 score segment into ordered int64 keys without temporaries."""
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.sm80_context_merge_fused import _order, _is_nan


@triton.jit
def _pack_stream(Scores, Lengths, Keys, Bad,
                 WIDTH: tl.constexpr, OFFSET: tl.constexpr,
                 ID_BITS: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    pos = tile*BLOCK + tl.arange(0, BLOCK)
    live = (pos < WIDTH) & (pos < tl.load(Lengths + row))
    addr = row.to(tl.int64)*WIDTH + pos
    raw = tl.load(Scores.to(tl.pointer_type(tl.int32)) + addr, mask=live, other=0)
    nan = _is_nan(raw)
    key = (_order(raw).to(tl.int64) << ID_BITS) | (pos.to(tl.int64) + OFFSET)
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
