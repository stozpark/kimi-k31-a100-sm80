# SPDX-License-Identifier: Apache-2.0
"""SM80 exact score/threshold compaction. Full causal score arithmetic."""
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.sm80_context_merge_fused import _order, _is_nan
from vllm.v1.attention.ops.sm80_prefill_key_reuse import _query, _key
from vllm.v1.attention.ops.mqa_logits_triton import _compute_mqa_splits


@triton.jit(do_not_specialize=["width", "num_keys", "num_splits", "offset", "audit_enabled"])
def _compact(Q, K, Scale, W, Starts, Ends, Cutoffs, Packed, Counters,
             Stats, Audit, stride_qm: tl.int64, stride_qh: tl.int64,
             stride_kn: tl.int64, stride_ks: tl.int64,
             stride_wm: tl.int64, stride_wh: tl.int64,
             width, num_keys, num_splits, offset, audit_enabled,
             CAP: tl.constexpr, TILES: tl.constexpr, ID_BITS: tl.constexpr,
             DIRECT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    start = tl.load(Starts + row)
    n = tl.minimum(tl.maximum(tl.load(Ends + row) - start, 0), width)
    tiles = tl.cdiv(n, 64)
    if split >= tiles:
        return
    cutoff = tl.load(Cutoffs + row)
    q, w = _query(Q, W, row, stride_qm, stride_qh, stride_wm, stride_wh, DIRECT)
    lane = tl.arange(0, 64)
    for tile in range(split, tiles, num_splits):
        pos = tile*64 + lane
        live = pos < n
        key, scale, valid = _key(K, Scale, start, n, pos, num_keys,
                                 stride_kn, stride_ks, DIRECT)
        dot = tl.dot(q, tl.trans(key), out_dtype=tl.float32)
        weighted = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
        scores = tl.where(valid, weighted * scale, float("-inf"))
        # Only debug/shadow materializes the actual score bits. This branch
        # is runtime-controlled, not a constexpr scorer specialization.
        if audit_enabled != 0:
            tl.store(Audit + row*width + pos, scores, mask=live)
        raw = scores.to(tl.int32, bitcast=True)
        nan = live & _is_nan(raw)
        ordered = (_order(raw).to(tl.int64) << ID_BITS) | (pos.to(tl.int64) + offset)
        keep = live & ~nan & (ordered > cutoff)
        count = tl.sum(keep.to(tl.int32), 0)
        base = (row*TILES + tile)*3
        tl.store(Stats+base, tl.sum(live.to(tl.int32), 0))
        tl.store(Stats+base+1, count)
        tl.store(Stats+base+2, tl.sum(nan.to(tl.int32), 0))
        if count > 0:
            # Atomic order affects only buffer order, never which valid
            # candidate is accepted. Overflow is detected and recomputed.
            dest = tl.atomic_add(Counters+row, count, sem="relaxed")
            index = dest + tl.cumsum(keep.to(tl.int32), 0) - 1
            tl.store(Packed + row*CAP + index, ordered,
                     mask=keep & (index >= 0) & (index < CAP))


def launch_compact(q, kv, weights, starts, ends, width, offset, id_bits,
                   cutoffs, capacity, *, direct_bf16=False, audit=False):
    """Return compact candidates, independent tile counts, and debug scores."""
    from vllm.platforms import current_platform
    k, scale = kv
    rows = q.shape[0]
    assert current_platform.is_cuda() and current_platform.is_device_capability(80)
    assert rows > 0 and q.shape == (rows,32,128)
    assert k.ndim == 2 and k.shape[1] == 128
    assert q.dtype == k.dtype == torch.float8_e4m3fn
    assert scale.shape == (k.shape[0],) and weights.shape == (rows,32)
    assert scale.dtype == weights.dtype == torch.float32
    assert starts.dtype == ends.dtype == torch.int32
    assert starts.shape == ends.shape == cutoffs.shape == (rows,)
    assert starts.is_contiguous() and ends.is_contiguous() and cutoffs.is_contiguous()
    assert cutoffs.dtype == torch.int64
    assert all(t.is_cuda and t.device == q.device for t in
               (q,k,scale,weights,starts,ends,cutoffs))
    assert 0 < capacity <= width and 1 <= id_bits <= 30
    assert 0 <= offset and offset+width <= 1 << id_bits
    q = (q if q.stride(-1)==1 else q.contiguous()).view(torch.uint8)
    k = (k if k.stride(-1)==1 else k.contiguous()).view(torch.uint8)
    tiles = triton.cdiv(width,64)
    packed = torch.zeros((rows,capacity), dtype=torch.int64, device=q.device)
    counters = torch.zeros(rows, dtype=torch.int32, device=q.device)
    stats = torch.zeros((rows,tiles,3), dtype=torch.int32, device=q.device)
    debug = torch.empty((rows,width) if audit else (1,), dtype=torch.float32,
                        device=q.device)
    splits = _compute_mqa_splits(rows,tiles,q.device.index)
    _compact[(rows,splits)](
        q,k,scale,weights,starts,ends,cutoffs,packed,counters,stats,debug,
        q.stride(0),q.stride(1),k.stride(0),scale.stride(0),
        weights.stride(0),weights.stride(1),
        width,k.shape[0],splits,offset,int(audit),capacity,tiles,id_bits,
        DIRECT=direct_bf16,num_warps=4)
    return packed,counters,stats,debug if audit else None
