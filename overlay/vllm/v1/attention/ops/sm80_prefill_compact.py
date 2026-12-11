# SPDX-License-Identifier: Apache-2.0
"""Exact fused threshold compaction with dense segment overflow recovery."""
import torch

from vllm.v1.attention.ops.sm80_prefill_stream import (
    checked_top, pack_block,
)


def compact_status(keys, counters, tile_stats, live, offset, bits, cutoffs):
    """Validate coverage, counts, bounds, threshold and unique token IDs."""
    rows, cap = keys.shape
    tiles = tile_stats.shape[1]
    expected_live = (live[:, None] - 64 * torch.arange(
        tiles, dtype=torch.int32, device=keys.device)[None, :]).clamp(0,64)
    seen, emitted, nans = tile_stats.unbind(dim=2)
    malformed = ((seen != expected_live) | (emitted < 0) | (nans < 0)
                 | (emitted+nans > expected_live)).any(dim=1)
    total = emitted.sum(dim=1, dtype=torch.int32)
    positive = keys > 0
    ids = keys & ((1 << bits)-1)
    invalid = (positive & ((keys <= cutoffs[:,None]) | (ids < offset)
                           | (ids >= offset+live[:,None]))).any(dim=1)
    ordered_ids = torch.where(positive, ids, 1 << bits).sort(dim=1).values
    duplicate = ((ordered_ids[:,1:] == ordered_ids[:,:-1])
                 & (ordered_ids[:,1:] != 1 << bits)).any(dim=1)
    corrupt = (malformed | invalid | duplicate | (keys < 0).any(dim=1)
               | (counters != total) | (counters < 0)
               | (positive.sum(dim=1) != counters.clamp(0,cap)))
    return counters > cap, corrupt, (nans != 0).any(dim=1)


def audit_emission(scores, live, offset, bits, cutoffs, keys, counters, nan):
    """Compare actual emitted payloads to an independent dense pack oracle.

    Even on overflow, each stored candidate must have its original score.
    A count check plus distinct valid IDs proves completeness without overflow.
    """
    expected, expected_nan = pack_block(scores, live, offset, bits)
    keep = expected > cutoffs[:,None]
    count = keep.sum(dim=1)
    pos = (keys & ((1 << bits)-1)) - offset
    source = expected.gather(1, pos.clamp(0,scores.shape[1]-1))
    good = (keys > 0)
    return ((count == counters) & (expected_nan == nan)
            & (~good | ((pos >= 0) & (pos < live[:,None]) & (source == keys)
                        & (keys > cutoffs[:,None]))).all(dim=1))


def live_bits_equal(a, b, lengths):
    pos = torch.arange(a.shape[1],device=a.device)[None,:]
    return bool(((a.view(torch.int32) == b.view(torch.int32))
                 | (pos >= lengths[:,None])).all())


def compact_stream_topk(score, q, kv, weights, ks, ke, width, k, block, *,
                        score_kwargs=None, observer=None, telemetry=None,
                        launch=None):
    """Seed exact top-(K+1), then score every key and emit only improvements.

    Overflow recomputes the entire owner segment with the reference scorer.
    Integrity failures also mark affected rows for native stock repair.
    The optional observer receives actual fused FP32 scores, never a proxy.
    """
    assert 1 <= width < 2**30 and 0 < k < block and block%64 == 0
    assert ks.shape == ke.shape == (q.shape[0],) and q.shape[0] > 0
    assert ks.dtype == ke.dtype == torch.int32
    assert kv[0].shape[0]+width < 2**31
    opts = dict(score_kwargs or {})
    if opts.get("key_reuse",False):
        raise ValueError("compact scorer and paired key reuse are separate experiments")
    if launch is None:
        from vllm.v1.attention.ops.sm80_prefill_compact_kernels import launch_compact
        launch = launch_compact
    rows = q.shape[0]
    bits = max(1,(width-1).bit_length())
    take = k+1
    lengths = ke.to(torch.int64)-ks.to(torch.int64)
    invalid = ((ks<0) | (ke>kv[0].shape[0]) | (lengths<0) | (lengths>width))
    lengths = torch.where(invalid,0,lengths).to(torch.int32).contiguous()
    safe = torch.where(invalid,0,ks).contiguous()
    running = torch.zeros((rows,take),dtype=torch.int64,device=q.device)
    bad = invalid.clone()
    info = dict(fused_blocks=0,overflow_blocks=0,integrity_blocks=0,
                dense_blocks=0,audit_ok=True)
    max_live = int(lengths.max().item())
    for offset in range(0,max_live,block):
        span = min(block,width-offset)
        live = (lengths-offset).clamp(0,span).contiguous()
        starts = (safe+offset).contiguous()
        ends = (starts+live).contiguous()
        dense = offset == 0
        debug = None
        if not dense:
            cutoff = running[:,-1].contiguous()
            cap = min(span,max(take,span//4))
            keys,counters,counts,debug = launch(
                q,kv,weights,starts,ends,span,offset,bits,cutoff,cap,
                direct_bf16=opts.get("direct_bf16",False),audit=observer is not None)
            overflow,corrupt,nan = compact_status(
                keys,counters,counts,live,offset,bits,cutoff)
            if observer is not None:
                observer(debug,offset,live)
                audit_ok = audit_emission(debug,live,offset,bits,cutoff,keys,counters,nan)
                corrupt |= ~audit_ok
            # One host decision per fused block. This is an eager prototype.
            over,fail = torch.stack((overflow.any(),corrupt.any())).tolist()
            info["fused_blocks"] += 1
            info["overflow_blocks"] += int(over)
            info["integrity_blocks"] += int(fail)
            info["audit_ok"] = info["audit_ok"] and not fail
            dense = over or fail
            bad |= corrupt | nan
            del counters,counts
            if dense:
                del keys
        if dense:
            info["dense_blocks"] += 1
            scores = score(q,kv,weights,starts,ends,span,**opts)
            assert scores.shape == (rows,span) and scores.dtype == torch.float32
            if observer is not None:
                if debug is None:
                    observer(scores,offset,live)
                else:
                    # Do not double count coverage; check the actual repair
                    # scorer against the already observed fused score bits.
                    info["audit_ok"] &= live_bits_equal(scores,debug,live)
            keys,nan = pack_block(scores,live,offset,bits)
            bad |= nan
            del scores
        del debug
        frontier,rejected = checked_top(keys,take)
        del keys
        bad |= rejected
        running,rejected = checked_top(torch.cat((running,frontier),dim=1),take)
        bad |= rejected
    bad |= (running.gt(0).sum(dim=1) != lengths.clamp(max=take))
    bad |= ((lengths>k) & ((running[:,k-1]>>bits)==(running[:,k]>>bits)))
    chosen = running[:,:k]
    ids = torch.where(chosen>0,chosen & ((1<<bits)-1),-1).to(torch.int32)
    if telemetry is not None:
        telemetry.update(info)
    return ids.contiguous(),bad.contiguous()
