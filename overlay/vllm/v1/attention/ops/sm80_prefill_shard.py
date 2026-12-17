# SPDX-License-Identifier: Apache-2.0
"""Experimental TP8 prefill query-row sharding, full FP32 score coverage.

Only replicated-key, uncompressed FP8, pure eager prefill is supported.
Shadow always returns the original rank-local stock output. Guarded mode
requires prior checkpoint-level replica/score and end-to-end qualification.
"""
from contextlib import nullcontext

import torch

PREFILL_MODES = ("shadow", "guarded", "shadow-rows", "guarded-rows")
SHADOW_MODES = ("shadow", "shadow-rows")
ROW_MODES = ("shadow-rows", "guarded-rows")


def long_context_shape(rows, width):
    """Conservative initial policy from paired TP8 component timings.

    Only shape metadata; no rank-local device read or extra collective.
    Width is the allocated score width, not a measured live-length statistic.
    The rectangle interpolates observed shapes; model validation is pending.
    """
    return 16 <= rows <= 128 and 262144 <= width <= 1048576


def fallback_runs(flags, *, max_runs=8):
    """Return contiguous rejected-row ranges, or a full window when fragmented.

    Each range is sliced directly from the original query/metadata, preserving
    ordering and avoiding dtype-specific gather operations on FP8 queries.
    """
    runs = []
    for i, flag in enumerate(flags):
        if flag:
            if runs and runs[-1][1] == i:
                runs[-1] = (runs[-1][0], i+1)
            else:
                runs.append((i, i+1))
    if len(runs) > max_runs:
        return [(0, len(flags))]
    return runs


def row_partition(rows, rank, world):
    if rows < 1 or not 0 <= rank < world:
        raise ValueError("invalid row partition")
    per = (rows + world - 1) // world
    return min(rank * per, rows), min((rank + 1) * per, rows), per


def certify(scores, ends, ids):
    """One flag per row; exact IEEE score ordering; no score quantization."""
    from vllm.v1.attention.ops.sm80_prefill_shard_kernels import threshold
    from vllm.v1.attention.ops.sm80_context_merge_fused import local_certificate

    rows, width = scores.shape
    k = ids.shape[1]
    assert scores.dtype == torch.float32 and ids.dtype == ends.dtype == torch.int32
    assert scores.is_contiguous() and ids.is_contiguous() and ends.is_contiguous()
    assert ids.shape == (rows, 2048) and ends.shape == (rows,)
    pivot = torch.empty(rows, dtype=torch.float32, device=scores.device)
    bad = torch.empty(rows, dtype=torch.bool, device=scores.device)
    threshold[(rows,)](scores, ends, ids, pivot, bad, width, k, num_warps=4)
    counts = local_certificate(scores, ends, 0, pivot, ids, bad)
    return (bad | (counts[:, 1] != 0) |
            ((ends > k) & ((counts[:, 0] != k) | (counts[:, 2] != k))))


def selection_delta(reference, other, ties):
    """Shadow-only census; callers must independently validate both outputs."""
    ordered = (reference == other).all(dim=1).tolist()
    same_set = (reference.sort(dim=1).values ==
                other.sort(dim=1).values).all(dim=1).tolist()
    return dict(ordered_equal=sum(ordered),
                order_only=sum(s and not o for s, o in zip(same_set, ordered)),
                tied_set_changed=sum(t and not s for t, s in zip(ties, same_set)),
                unique_set_changed=sum(not t and not s for t, s in zip(ties, same_set)))



def run_window(mode, q, kv, weights, ks, ke, width, out, backend, tp,
               *, layer_name="", direct_bf16=False, key_reuse=False,
               score_block=0, fused_score=False, long_context_only=False,
               audit_scope=None, window_stats=None,
               dynamic_certificate=False, trace=False, paged_owner=None, ensure_kv=None,
               full_repair=False, image_window=False, chunk_requests=1, mixed_decode=False):
    """Return whether a supported window was handled.

    Each owner scores its rows against the complete gathered keys. Legacy
    modes retain full-window fallback. Row modes recompute rejected runs
    independently on every rank with the unchanged stock scorer/selector.
    Eager host synchronization is intentional in this prototype.
    """
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
    from vllm.v1.attention.ops.sm80_indexer_audit import (
        _gather_objects, _emit, replica_equal, row_selection, same_bits,
        unique_sets_equal,
    )
    rows = q.shape[0]
    k = out.shape[1]
    if audit_scope is not None and mode not in SHADOW_MODES:
        raise ValueError("bounded audit is only allowed with stock-returning shadow")
    def status(route, reason, rejected=0, recomputed=0):
        if window_stats is not None:
            window_stats.update(route=route, reason=reason,
                                rejected_rows=rejected, recomputed_rows=recomputed)
    if long_context_only:
        if (mode not in ROW_MODES or not key_reuse or direct_bf16
                or score_block or fused_score):
            raise ValueError("long-context policy is qualified only for the paired row-shard experiment")
        if not long_context_shape(rows, width):
            status("stock", "shape_policy")
            if mode in SHADOW_MODES and audit_scope is None:
                _emit(tp, dict(kind="prefill", layer=str(layer_name), mode=mode,
                               status="SKIP_SHAPE_POLICY", rows=rows, width=width))
            return False
    if (mode not in PREFILL_MODES or tp.world_size != 8
            or torch.cuda.is_current_stream_capturing()
            or not (8 if mode in ROW_MODES else 32) <= rows <= 12288 or width < 4096
            or q.shape != (rows, 32, 128) or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows, 32) or weights.dtype != torch.float32
            or ks.shape != (rows,) or ke.shape != (rows,)
            or ks.dtype != torch.int32 or ke.dtype != torch.int32
            or (key_reuse and (not ks.is_contiguous() or not ke.is_contiguous()))
            or kv[0].dtype != torch.float8_e4m3fn or kv[1].dtype != torch.float32
            or ((rows + 7) // 8) * width >= 2**31
            or k != 2048 or out.shape != (rows, k)
            or out.dtype != torch.int32 or not out.is_contiguous()
            or backend not in ("auto", "persistent", "per_row")):
        status("stock", "unsupported_shape")
        return False
    if audit_scope is not None:
        from vllm.v1.attention.ops.sm80_prefill_telemetry import select_shadow
        selected, reason = select_shadow(tp, layer_name, rows, width, *audit_scope)
        if not selected:
            status("stock", "audit_"+reason)
            return False
    if dynamic_certificate and (mode not in ROW_MODES or score_block or fused_score):
        raise ValueError("dynamic certificate requires dense row sharding")
    if score_block not in (0, 8192, 16384, 32768, 65536, 131072):
        raise ValueError("unsupported prefill score block size")
    if score_block and mode not in ROW_MODES:
        raise ValueError("streaming selection requires strict row fallback mode")
    if fused_score and (not score_block or key_reuse):
        raise ValueError("fused score requires score block and excludes paired key reuse")
    streaming = (score_block > 0 and width >= 4*score_block
                 and width < 2**30 and kv[0].shape[0]+width < 2**31)
    compact = streaming and fused_score
    compact_info = dict(fused_blocks=0, overflow_blocks=0, integrity_blocks=0,
                        dense_blocks=0, audit_ok=True)
    ends = (ke - ks).contiguous()
    selector = get_indexer_topk(backend)

    shadow = mode in SHADOW_MODES
    row_mode = mode in ROW_MODES

    def span(phase):
        return torch.cuda.nvtx.range("SM80_PREFILL/" + phase) if trace else nullcontext()

    def stock(first=0, last=rows):
        with span("stock_score"):
            if ensure_kv is not None:
                ensure_kv()
            full = score(q[first:last], kv, weights[first:last], ks[first:last],
                         ke[first:last], width)
        result = torch.full((last-first, k), -1, device=q.device, dtype=torch.int32)
        with span("stock_topk"):
            selector.forward_prefill(full, None, ends[first:last], result, k)
        return full, result

    if shadow:
        # Verify shared logical row metadata before the score-byte collectives.
        meta = (str(layer_name), rows, width, backend, ks.tolist(), ke.tolist(),
                mode, bool(direct_bf16), bool(key_reuse), score_block, streaming, compact,
                bool(long_context_only), bool(dynamic_certificate), bool(trace),
                tuple(q.shape), tuple(weights.shape), tuple(kv[0].shape),
                tuple(kv[1].shape), chunk_requests, mixed_decode, bool(image_window), bool(full_repair), paged_owner is not None)
        metas = _gather_objects(meta, tp)
        if any(m != metas[0] for m in metas):
            raise RuntimeError("SM80 prefill audit: TP metadata mismatch")
        if not all(0 <= s <= e <= kv[0].shape[0] and e-s <= width
                   for s,e in zip(meta[4],meta[5])):
            raise RuntimeError("SM80 prefill audit: invalid causal ranges")
    first, last, per = row_partition(rows, tp.rank_in_group, tp.world_size)
    full = result = local = None
    owner_ok = True
    observer = None
    if shadow and streaming:
        # Compare actual streamed score blocks before they are released.
        full, result = stock()
        lengths = ends.tolist()
        observed = [0] * (last-first)

        def observer(scores, offset, live):
            nonlocal owner_ok
            for i, n in enumerate(live.tolist()):
                if n:
                    match = (offset == observed[i] and offset+n <= lengths[first+i]
                             and same_bits(scores[i,:n], full[first+i,offset:offset+n]))
                    owner_ok = owner_ok and match
                    observed[i] += n
    ids = torch.full((last-first, k), -1, dtype=torch.int32, device=q.device)
    if first < last:
        codec = {"direct_bf16": True} if direct_bf16 else {}
        if key_reuse:
            codec["key_reuse"] = True
        if compact:
            from vllm.v1.attention.ops.sm80_prefill_compact import compact_stream_topk
            ids, flags = compact_stream_topk(score, q[first:last], kv, weights[first:last],
                                             ks[first:last], ke[first:last], width, k,
                                             score_block, score_kwargs=codec, observer=observer,
                                             telemetry=compact_info if shadow else None)
        elif streaming:
            from vllm.v1.attention.ops.sm80_prefill_stream import stream_topk
            ids, flags = stream_topk(score, q[first:last], kv, weights[first:last],
                                     ks[first:last], ke[first:last], width, k,
                                     score_block, score_kwargs=codec, observer=observer)
        else:
            with span("owner_score"):
                if paged_owner is not None:
                    local = paged_owner(q[first:last], weights[first:last], ends[first:last])
                else:
                    local = score(q[first:last], kv, weights[first:last],
                                  ks[first:last], ke[first:last], width, **codec)
            with span("owner_topk"):
                selector.forward_prefill(local, None, ends[first:last], ids, k)
            with span("certificate_dynamic" if dynamic_certificate else "certificate_static"):
                if dynamic_certificate:
                    from vllm.v1.attention.ops.sm80_prefill_shard_kernels import dynamic_certificate as check
                    flags = check(local, ends[first:last], ids)
                else:
                    flags = certify(local, ends[first:last], ids)
    else:
        flags = torch.empty(0, dtype=torch.bool, device=q.device)
    if shadow and streaming:
        owner_ok = owner_ok and observed == lengths[first:last]
        if compact:
            owner_ok = owner_ok and compact_info["audit_ok"]
    with span("candidate_packet"):
        packet = torch.full((per, k+4), -1, dtype=torch.int32, device=q.device)
        packet[:last-first, :k].copy_(ids)
        packet[:last-first, k].copy_(flags.to(torch.int32))
    if streaming:
        # A malformed range must not reach a native selector or repair.
        # Exchange one status per rank, even when that rank has no owner rows.
        delta = ke.to(torch.int64) - ks.to(torch.int64)
        invalid = ((ks < 0) | (ke > kv[0].shape[0]) | (delta < 0) | (delta > width)).any()
        packet[0,k+1].copy_(invalid.to(torch.int32))
    with span("tp_allgather"):
        gathered_all = tp.all_gather(packet, dim=0)
    if streaming and bool((gathered_all[::per,k+1] != 0).any()):
        raise RuntimeError("SM80 streaming prefill: invalid causal range")
    gathered = gathered_all[:rows]
    # The host must know whether native rank-local repair is needed.
    # Do not remove this synchronization by accepting uncertified IDs.
    with span("flag_d2h_and_plan"):
        if row_mode and (shadow or window_stats is not None or
                         not (full_repair or paged_owner is not None)):
            rejected = (gathered[:, k] != 0).tolist()
            runs = fallback_runs(rejected)
            fallback = bool(runs)
            # Preserve native selector launch geometry, including row offsets.
            if fallback and (full_repair or paged_owner is not None):
                runs = [(0, rows)]
        else:
            fallback = bool((gathered[:, k] != 0).any())
            rejected = None
            runs = [(0, rows)] if fallback else []

    def repair(target, reference=None):
        # Preserve the rank-local native selection rule on rejected rows.
        # Native ties may still be nondeterministic (including stock A/A).
        # A valid tied-set difference is recorded, not a score/selection failure.
        bits_ok = True
        for lo, hi in runs:
            logits, chosen = stock(lo, hi)
            if reference is not None:
                for i, n in enumerate(lengths[lo:hi]):
                    match = same_bits(logits[i, :n], reference[lo+i, :n])
                    bits_ok = bits_ok and match
            target[lo:hi].copy_(chosen)
            del logits, chosen
        return bits_ok

    if not shadow:
        del local
        # A full repair overwrites every ID. Avoid copying discarded
        # proposals into the destination (32 MiB per 4096 x 2048 window).
        if runs != [(0, rows)]:
            with span("publish"):
                out.copy_(gathered[:, :k])
        with span("repair"):
            repair(out)
        if window_stats is not None:
            nbad = sum(rejected) if rejected is not None else int((gathered[:,k]!=0).sum().item())
            status("guarded", "repaired" if fallback else "accepted",
                   nbad, sum(hi-lo for lo,hi in runs))
        return True

    # Debug-only: full reference on every rank, plus exact comparisons of
    # replicated live score bits and the ACTUAL owner scores. Avoid comparing
    # uninitialized padding outside the causal row.
    if full is None:
        full, result = stock()
    lengths = ends.tolist()
    replica_ok = replica_equal(q, tp)
    weight_ok = replica_equal(weights, tp)
    score_ok = True
    for row, n in enumerate(lengths):
        match = replica_equal(full[row, :n], tp)
        score_ok = score_ok and match
    if not streaming:
        owner_ok = all(same_bits(local[row-first, :lengths[row]],
                                 full[row, :lengths[row]])
                       for row in range(first,last))
    # Do not hold owner scores during subsequent full-window repair.
    del local
    valid, ties = row_selection(full, lengths, result)
    proposed = gathered[:, :k].contiguous()
    candidate_valid, candidate_ties = row_selection(full, lengths, proposed)
    sets_ok = unique_sets_equal(result, proposed, ties)
    guard_ok = all(not tie or bool(gathered[row, k])
                   for row,tie in enumerate(ties))
    # Repeat the native selector on the identical stock tensor and geometry.
    # This isolates selector A/A from score recomputation and does not change
    # the stock output that is returned. Never execute on the guarded path.
    aa = torch.full_like(result, -1)
    selector.forward_prefill(full, None, ends, aa, k)
    aa_valid, aa_ties = row_selection(full, lengths, aa)
    aa_ok = (all(aa_valid) and aa_ties == ties and
             unique_sets_equal(result, aa, ties))
    aa_delta = selection_delta(result, aa, ties)
    del aa
    repaired_ok = True
    repair_bits_ok = True
    # Legacy full-window fallback returns native stock. Row modes must audit
    # the actual repaired IDs, not just the pre-repair owner proposal.
    repaired = None if fallback and not row_mode else proposed
    if row_mode:
        repaired = proposed.clone()
        repair_bits_ok = repair(repaired, reference=full)
        repaired_valid, repaired_ties = row_selection(full, lengths, repaired)
        repaired_ok = (all(repaired_valid) and repaired_ties == ties and
                       unique_sets_equal(result, repaired, ties))
    ab_delta = selection_delta(result, repaired, ties) if repaired is not None else None
    repaired_exact = (not (ab_delta["tied_set_changed"] or
                           ab_delta["unique_set_changed"]) if ab_delta is not None else None)
    checks = (replica_ok, weight_ok, score_ok, owner_ok, all(valid),
              all(candidate_valid), candidate_ties == ties, sets_ok, guard_ok,
              repair_bits_ok, repaired_ok, aa_ok)
    reports = _gather_objects(checks, tp)
    names = ("replica", "weight", "score", "owner", "reference_valid",
             "candidate_valid", "ties", "sets", "guard", "repair_bits", "repair_selection", "stock_aa_selection")
    failures = {rank: [name for name, passed in zip(names, report) if not passed]
                for rank, report in enumerate(reports) if not all(report)}
    del repaired
    deltas = _gather_objects(dict(stock_aa=aa_delta, candidate_ab=ab_delta), tp)
    compact_reports = _gather_objects(compact_info, tp) if compact else []
    ok = all(all(x) for x in reports)
    # Report actual eligible same-start pairs across all owner partitions.
    # A requested option alone is not evidence of kernel coverage.
    reused_pairs = 0
    shared_live_keys = 0
    if key_reuse:
        starts = meta[4]
        for rank in range(tp.world_size):
            lo, hi, _ = row_partition(rows, rank, tp.world_size)
            for i in range(lo, hi-1, 2):
                if starts[i] == starts[i+1] and min(lengths[i], lengths[i+1]) > 0:
                    reused_pairs += 1
                    shared_live_keys += min(lengths[i], lengths[i+1])
    _emit(tp, dict(kind="prefill", layer=str(layer_name), mode=mode,
                   status="PASS" if ok else "FAIL_PREFILL", rows=rows,
                   width=width, cutoff_ties=sum(ties), fallback=fallback,
                   rejected_rows=sum(rejected) if rejected is not None else None,
                   recomputed_rows=sum(hi-lo for lo,hi in runs),
                   fallback_runs=len(runs), direct_bf16=direct_bf16,
                   key_reuse=key_reuse, long_context_only=long_context_only,
                   dynamic_certificate=dynamic_certificate,
                   chunk_requests=chunk_requests, mixed_decode=mixed_decode,
                   image_window=image_window, paged_owner=paged_owner is not None, reused_pairs=reused_pairs,
                   shared_live_keys=shared_live_keys,
                   score_block=score_block, streaming=streaming,
                   fused_score=compact, compact_per_rank=compact_reports,
                   streamed_owner_score_bits=owner_ok if streaming else None,
                   repair_score_bits=repair_bits_ok, repair_exact_set=repaired_exact,
                   repair_semantic_selection=repaired_ok if repaired_exact is not None else None,
                   selection_deltas_per_rank=deltas,
                   tie_replay_scope=("full" if runs == [(0, rows)] else
                                     "partial" if runs else "none"),
                   model_quality_gate="NOT_EVALUATED",
                   full_window_repair=runs == [(0, rows)], failed_checks=failures,
                   stock_returned=ok, checks=reports))
    if not ok:
        raise RuntimeError("SM80 prefill audit: exact score/selection mismatch")
    out.copy_(result)
    if window_stats is not None:
        nbad = sum(rejected) if rejected is not None else int((gathered[:,k]!=0).sum().item())
        status("shadow", "audited", nbad, sum(hi-lo for lo,hi in runs))
    return True
