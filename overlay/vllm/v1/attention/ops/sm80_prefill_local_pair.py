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
                   *, layer_name="", audit_scope=None, window_stats=None, trace=False):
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
    ends = (ke-ks).contiguous()
    selector = get_indexer_topk(backend)
    if not shadow:
        # Full local score coverage, original native selector and original
        # output buffer. No candidate exchange, certificate or host read.
        with span("local_pair_score"):
            scores = score(q,kv,weights,ks,ke,width,key_reuse=True)
        with span("local_pair_topk"):
            selector.forward_prefill(scores,None,ends,out,2048)
        status("local_pair","active")
        return True

    from vllm.v1.attention.ops.sm80_indexer_audit import (
        _emit, _gather_objects, same_bits, row_selection, unique_sets_equal,
    )
    from vllm.v1.attention.ops.sm80_prefill_shard import selection_delta
    starts, lengths = ks.tolist(),ends.tolist()
    meta=(str(layer_name),rows,width,backend,starts,lengths)
    metas=_gather_objects(meta,tp)
    if any(m!=meta for m in metas):
        raise RuntimeError("rank-local pair shadow metadata mismatch")
    if not all(0<=n<=width and 0<=s<=s+n<=kv[0].shape[0]
               for s,n in zip(starts,lengths)):
        raise RuntimeError("invalid rank-local pair causal ranges")
    candidate = score(q,kv,weights,ks,ke,width,key_reuse=True)
    reference = score(q,kv,weights,ks,ke,width)
    proposed = torch.full_like(out,-1)
    selector.forward_prefill(candidate,None,ends,proposed,2048)
    # Actual native stock result is written into the original caller buffer.
    selector.forward_prefill(reference,None,ends,out,2048)
    score_ok = all(same_bits(candidate[i,:n],reference[i,:n])
                   for i,n in enumerate(lengths))
    valid,ties = row_selection(reference,lengths,out)
    proposed_valid,proposed_ties = row_selection(reference,lengths,proposed)
    sets_ok = unique_sets_equal(out,proposed,ties)
    # Same native selector, identical reference scores and launch geometry.
    # A tie can change identities without changing any selected score.
    aa = torch.full_like(out,-1)
    selector.forward_prefill(reference,None,ends,aa,2048)
    aa_valid,aa_ties = row_selection(reference,lengths,aa)
    aa_ok = all(aa_valid) and aa_ties == ties and unique_sets_equal(out,aa,ties)
    checks=(score_ok,all(valid),all(proposed_valid),ties==proposed_ties,sets_ok,aa_ok)
    reports=_gather_objects(checks,tp)
    ok=all(all(x) for x in reports)
    deltas=_gather_objects(dict(stock_aa=selection_delta(out,aa,ties),
                               candidate_ab=selection_delta(out,proposed,ties)),tp)
    _emit(tp,dict(kind="prefill_local_pair",layer=str(layer_name),mode=mode,
                  status="PASS" if ok else "FAIL_PREFILL_LOCAL_PAIR",
                  rows=rows,width=width,cutoff_ties=sum(ties),
                  checks=reports,stock_returned=ok,selection_deltas_per_rank=deltas,
                  model_quality_gate="NOT_EVALUATED"))
    if not ok:
        raise RuntimeError("rank-local pair shadow score or native selected set mismatch")
    status("shadow","local_pair_audited")
    return True
