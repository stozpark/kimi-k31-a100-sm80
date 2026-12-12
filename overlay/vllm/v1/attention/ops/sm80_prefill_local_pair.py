# SPDX-License-Identifier: Apache-2.0
"""Independent rank-local paired scorer; native Top-k, no sharded repair.

Active is an unqualified experiment until real-model shadow and latency
gates pass. No per-window score audit in active; do not use it as a way
to bypass the row-shard certificate.
"""
from contextlib import nullcontext

import torch


def eligible_shape(rows, width):
    # Conservative long-context-only policy, not a measured crossover.
    return 2 <= rows <= 12288 and 262144 <= width <= 1048576 and rows*width < 2**31


def run_local_pair(mode, q, kv, weights, ks, ke, width, out, backend, tp,
                   *, layer_name="", audit_scope=None, window_stats=None, trace=False,
                   zero_start=False):
    rows = q.shape[0]
    def status(route, reason):
        if window_stats is not None:
            window_stats.update(route=route, reason=reason,
                                rejected_rows=0, recomputed_rows=0)
    if mode not in ("shadow","active"):
        raise ValueError("invalid rank-local paired prefill mode")
    if audit_scope is not None and mode != "shadow":
        raise ValueError("bounded local pair audit requires shadow")
    if (not eligible_shape(rows,width) or tp.world_size != 8
            or torch.cuda.is_current_stream_capturing()
            or q.shape != (rows,32,128) or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows,32) or weights.dtype != torch.float32
            or ks.shape != ke.shape or ks.shape != (rows,)
            or ks.dtype != torch.int32 or ke.dtype != torch.int32
            or not ks.is_contiguous() or not ke.is_contiguous()
            or kv[0].dtype != torch.float8_e4m3fn or kv[1].dtype != torch.float32
            or out.shape != (rows,2048) or out.dtype != torch.int32
            or not out.is_contiguous() or backend not in ("auto","persistent","per_row")):
        status("stock","local_pair_unsupported")
        return False

    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
    def span(name):
        return torch.cuda.nvtx.range("SM80_PREFILL/"+name) if trace else nullcontext()

    shadow = mode == "shadow"
    if shadow and audit_scope is not None:
        from vllm.v1.attention.ops.sm80_prefill_telemetry import select_shadow
        selected, reason = select_shadow(tp,layer_name,rows,width,*audit_scope)
        if not selected:
            status("stock","audit_"+reason)
            return False
    # Only the ordinary C1 chunk builder can certify zero_start. The
    # allowed backends all resolve to the same native per-row prefill op
    # with either None or explicit zero row starts. That CUDA op reads,
    # but does not write, these two int32 arrays. Reuse the existing
    # metadata; no ke-ks kernel or zeros_like(row_ends) allocation/fill.
    ends = ke if zero_start else (ke-ks).contiguous()
    selector_starts = ks if zero_start else None
    selector = get_indexer_topk(backend)
    if not shadow:
        # Full local score coverage, original native selector and original
        # output buffer. No candidate exchange, certificate or host read.
        with span("local_pair_score"):
            scores = score(q,kv,weights,ks,ke,width,key_reuse=True)
        with span("local_pair_topk"):
            selector.forward_prefill(scores,selector_starts,ends,out,2048)
        status("local_pair","active")
        return True

    from vllm.v1.attention.ops.sm80_indexer_audit import (
        _emit, _gather_objects, same_bits, row_selection, unique_sets_equal,
    )
    starts, lengths = ks.tolist(),ends.tolist()
    meta=(str(layer_name),rows,width,backend,starts,lengths,bool(zero_start))
    metas=_gather_objects(meta,tp)
    if any(m!=meta for m in metas):
        raise RuntimeError("rank-local pair shadow metadata mismatch")
    if zero_start and any(starts):
        raise RuntimeError("rank-local pair zero-start metadata proof failed")
    if not all(0<=n<=width and 0<=s<=s+n<=kv[0].shape[0]
               for s,n in zip(starts,lengths)):
        raise RuntimeError("invalid rank-local pair causal ranges")
    candidate = score(q,kv,weights,ks,ke,width,key_reuse=True)
    reference = score(q,kv,weights,ks,ke,width)
    proposed = torch.full_like(out,-1)
    selector.forward_prefill(candidate,selector_starts,ends,proposed,2048)
    # Actual native stock result uses its original relative ends/None starts
    # and is written into the original caller buffer.
    stock_ends = (ke-ks).contiguous() if zero_start else ends
    selector.forward_prefill(reference,None,stock_ends,out,2048)
    score_ok = all(same_bits(candidate[i,:n],reference[i,:n])
                   for i,n in enumerate(lengths))
    valid,ties = row_selection(reference,lengths,out)
    proposed_valid,proposed_ties = row_selection(reference,lengths,proposed)
    sets_ok = unique_sets_equal(out,proposed,[False]*rows)
    checks=(score_ok,all(valid),all(proposed_valid),ties==proposed_ties,sets_ok)
    reports=_gather_objects(checks,tp)
    ok=all(all(x) for x in reports)
    _emit(tp,dict(kind="prefill_local_pair",layer=str(layer_name),mode=mode,
                  status="PASS" if ok else "FAIL_PREFILL_LOCAL_PAIR",
                  rows=rows,width=width,cutoff_ties=sum(ties),zero_start=bool(zero_start),
                  checks=reports,stock_returned=ok))
    if not ok:
        raise RuntimeError("rank-local pair shadow score or native selected set mismatch")
    status("shadow","local_pair_audited")
    return True
