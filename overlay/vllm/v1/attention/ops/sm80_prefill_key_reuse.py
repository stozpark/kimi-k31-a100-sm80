# SPDX-License-Identifier: Apache-2.0
"""SM80 paired-query prefill scorer.

Two independent stock-shaped BF16 dots share a decoded K tile only when
the logical key starts match. No head concatenation or new reduction.
The original scorer remains the reference and the fallback.
"""
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.common import e4m3_uint8_to_f32
from vllm.v1.attention.ops.mqa_logits_triton import (
    _compute_mqa_splits, _e4m3_to_bf16_exact,
)


@triton.jit
def _decode(raw, DIRECT: tl.constexpr):
    if DIRECT:
        return _e4m3_to_bf16_exact(raw)
    else:
        return e4m3_uint8_to_f32(raw).to(tl.bfloat16)


@triton.jit
def _query(Q, W, row, stride_qm, stride_qh, stride_wm, stride_wh,
           DIRECT: tl.constexpr):
    h = tl.arange(0, 32)
    d = tl.arange(0, 128)
    raw = tl.load(Q + row * stride_qm + h[:, None].to(tl.int64) * stride_qh
                  + d[None, :])
    w = tl.load(W + row * stride_wm + h.to(tl.int64) * stride_wh).to(tl.float32)
    return _decode(raw, DIRECT), w


@triton.jit
def _key(K, Scale, start, length, pos, num_keys, stride_kn, stride_ks,
         DIRECT: tl.constexpr):
    d = tl.arange(0, 128)
    idx = start.to(tl.int64) + pos.to(tl.int64)
    valid = (pos < length) & (idx >= 0) & (idx < num_keys)
    raw = tl.load(K + idx[:, None] * stride_kn + d[None, :],
                  mask=valid[:, None], other=0)
    scale = tl.load(Scale + idx * stride_ks, mask=valid, other=0.).to(tl.float32)
    return _decode(raw, DIRECT), scale, valid


@triton.jit
def _write(Out, row, stride_om, width, pos, length, q, w, key, scale, valid):
    # Identical individual [32,128] x [128,64] dot and 32-head reduction.
    dot = tl.dot(q, tl.trans(key), out_dtype=tl.float32)
    weighted = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
    scores = tl.where(valid & (pos < length), weighted * scale, float("-inf"))
    tl.store(Out + row * stride_om + pos, scores, mask=pos < width)


@triton.jit(do_not_specialize=["rows", "width", "num_keys", "num_splits"])
def _paired(Q, K, Scale, W, Starts, Ends, Out,
            stride_qm: tl.int64, stride_qh: tl.int64,
            stride_kn: tl.int64, stride_ks: tl.int64,
            stride_wm: tl.int64, stride_wh: tl.int64,
            stride_om: tl.int64, rows, width, num_keys, num_splits,
            DIRECT: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * 2
    # Odd last row: use a valid pointer for the otherwise unused partner.
    has1 = row0 + 1 < rows
    row1 = tl.minimum(row0 + 1, rows - 1)
    split = tl.program_id(1)
    start0 = tl.load(Starts + row0)
    start1 = tl.load(Starts + row1)
    n0 = tl.minimum(tl.maximum(tl.load(Ends + row0) - start0, 0), width)
    n1 = tl.where(has1, tl.minimum(tl.maximum(tl.load(Ends + row1) - start1, 0),
                                  width), 0)
    tiles0 = tl.cdiv(n0, 64)
    tiles1 = tl.cdiv(n1, 64)
    tiles = tl.maximum(tiles0, tiles1)
    if split >= tiles:
        return
    q0, w0 = _query(Q, W, row0, stride_qm, stride_qh, stride_wm, stride_wh, DIRECT)
    q1, w1 = _query(Q, W, row1, stride_qm, stride_qh, stride_wm, stride_wh, DIRECT)
    offs = tl.arange(0, 64)
    # This is a uniform device branch, not a host read or a pruning decision.
    # Different starts cannot share a tile: retain both independent ranges.
    if start0 == start1:
        maximum = tl.maximum(n0, n1)
        for tile in range(split, tiles, num_splits):
            pos = tile * 64 + offs
            key, scale, valid = _key(K, Scale, start0, maximum, pos, num_keys,
                                     stride_kn, stride_ks, DIRECT)
            if tile < tiles0:
                _write(Out, row0, stride_om, width, pos, n0, q0, w0, key, scale, valid)
            if tile < tiles1:
                _write(Out, row1, stride_om, width, pos, n1, q1, w1, key, scale, valid)
    else:
        for tile in range(split, tiles0, num_splits):
            pos = tile * 64 + offs
            key, scale, valid = _key(K, Scale, start0, n0, pos, num_keys,
                                     stride_kn, stride_ks, DIRECT)
            _write(Out, row0, stride_om, width, pos, n0, q0, w0, key, scale, valid)
        for tile in range(split, tiles1, num_splits):
            pos = tile * 64 + offs
            key, scale, valid = _key(K, Scale, start1, n1, pos, num_keys,
                                     stride_kn, stride_ks, DIRECT)
            _write(Out, row1, stride_om, width, pos, n1, q1, w1, key, scale, valid)


def launch_pair(q, k, scale, weights, starts, ends, out, *, direct_bf16=False):
    """Inputs are original FP8 bytes; output is the original FP32 layout."""
    import torch
    rows, heads, dim = q.shape
    width = out.shape[1]
    assert rows >= 2 and (heads, dim) == (32, 128)
    assert q.dtype == k.dtype == torch.uint8
    assert scale.dtype == weights.dtype == out.dtype == torch.float32
    assert starts.dtype == ends.dtype == torch.int32
    assert starts.shape == ends.shape == (rows,)
    assert starts.is_contiguous() and ends.is_contiguous()
    assert q.stride(-1) == k.stride(-1) == 1
    assert k.ndim == 2 and k.shape[1] == dim and scale.shape == (k.shape[0],)
    assert weights.shape == (rows, heads) and out.shape == (rows, width)
    assert all(t.is_cuda and t.device == q.device for t in
               (q, k, scale, weights, starts, ends, out))
    assert width > 0 and out.is_contiguous()
    groups = triton.cdiv(rows, 2)
    splits = _compute_mqa_splits(groups, triton.cdiv(width, 64), q.device.index)
    _paired[(groups, splits)](
        q, k, scale, weights, starts, ends, out,
        q.stride(0), q.stride(1), k.stride(0), scale.stride(0),
        weights.stride(0), weights.stride(1), out.stride(0),
        rows, width, k.shape[0], splits, DIRECT=direct_bf16, num_warps=4,
    )


@triton.jit(do_not_specialize=["rows", "width", "num_splits"])
def _paged_pair(Q, Cache, W, Ends, Table, Out,
                stride_qm: tl.int64, stride_qh: tl.int64, stride_page: tl.int64,
                stride_wm: tl.int64, stride_wh: tl.int64, stride_om: tl.int64,
                rows, width, num_splits, PAGE: tl.constexpr, SINGLE: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * 2
    row1 = tl.minimum(row0 + 1, rows - 1)
    split = tl.program_id(1)
    n0 = tl.load(Ends + row0)
    n1 = tl.where(row0 + 1 < rows, tl.load(Ends + row1), 0)
    tiles0 = tl.cdiv(n0, 64)
    tiles1 = tl.cdiv(n1, 64)
    tiles = tl.maximum(tiles0, tiles1)
    if split >= tiles:
        return
    q0, w0 = _query(Q, W, row0, stride_qm, stride_qh, stride_wm, stride_wh, False)
    q1, w1 = _query(Q, W, row1, stride_qm, stride_qh, stride_wm, stride_wh, False)
    d = tl.arange(0, 128)
    for tile in range(split, tiles, num_splits):
        pos = tile * 64 + tl.arange(0, 64)
        valid = pos < tl.maximum(n0, n1)
        if SINGLE:
            # Tile starts before max(n0,n1), and cannot straddle a page.
            page = tl.load(Table + tile * 64 // PAGE).to(tl.int64)
            base = page * stride_page + tl.full((64,), 0, tl.int64)
        else:
            base = tl.load(Table + pos // PAGE, valid, other=0).to(tl.int64) * stride_page
        offset = (pos % PAGE).to(tl.int64)
        raw = tl.load(Cache + (base + offset * 128)[:, None] + d[None, :],
                      valid[:, None], other=0)
        scale_ptr = (Cache + base + PAGE * 128 + offset * 4).to(tl.pointer_type(tl.float32))
        scale = tl.load(scale_ptr, valid, other=0.)
        key = _decode(raw, False)
        if tile < tiles0:
            _write(Out, row0, stride_om, width, pos, n0, q0, w0, key, scale, valid)
        if tile < tiles1:
            _write(Out, row1, stride_om, width, pos, n1, q1, w1, key, scale, valid)


def launch_paged_pair(q, cache, weights, lengths, table, width, *, single=True):
    """C1 only. Caller has validated live pages and causal bounds."""
    import torch
    rows = q.shape[0]
    page = cache.shape[1]
    assert q.stride(-1) == 1 and lengths.is_contiguous()
    assert q.device == lengths.device == cache.device == weights.device == table.device
    out = torch.empty((rows, width), device=q.device, dtype=torch.float32)
    groups = triton.cdiv(rows, 2)
    splits = _compute_mqa_splits(groups, triton.cdiv(width, 64), q.device.index)
    _paged_pair[(groups, splits)](
        q.view(torch.uint8), cache, weights, lengths, table, out,
        q.stride(0), q.stride(1), cache.stride(0), weights.stride(0),
        weights.stride(1), out.stride(0), rows, width, splits,
        PAGE=page, SINGLE=single and page % 64 == 0, num_warps=4)
    return out
