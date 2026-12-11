# SPDX-License-Identifier: Apache-2.0
"""Experimental TP8 prefill query-row sharding, full FP32 score coverage.

Only replicated-key, uncompressed FP8, pure eager prefill is supported.
Shadow always returns the original rank-local stock output. Guarded mode
requires prior checkpoint-level replica/score and end-to-end qualification.
"""
import torch


def row_partition(rows, rank, world):
    if rows < 1 or not 0 <= rank < world:
        raise ValueError("invalid row partition")
    per = (rows + world - 1) // world
    return min(rank * per, rows), min((rank + 1) * per, rows), per


def certify(scores, ends, ids):
    """One flag per row; exact IEEE score ordering; no score quantization."""
    from vllm.triton_utils import tl, triton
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


def run_window(mode, q, kv, weights, ks, ke, width, out, backend, tp,
               *, layer_name=""):
    """Return whether a supported window was handled.

    Each owner scores its rows against the complete gathered keys. A bad
    certificate anywhere triggers the original full-window stock path on
    every rank. Eager host synchronization is intentional in this prototype.
    """
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
    from vllm.v1.attention.ops.sm80_indexer_audit import (
        _gather_objects, _emit, replica_equal, row_selection, same_bits,
        unique_sets_equal,
    )
    rows = q.shape[0]
    k = out.shape[1]
    if (mode not in ("shadow", "guarded") or tp.world_size != 8
            or torch.cuda.is_current_stream_capturing()
            or not 32 <= rows <= 12288 or width < 4096
            or q.shape != (rows, 32, 128) or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows, 32) or weights.dtype != torch.float32
            or ks.shape != (rows,) or ke.shape != (rows,)
            or ks.dtype != torch.int32 or ke.dtype != torch.int32
            or kv[0].dtype != torch.float8_e4m3fn or kv[1].dtype != torch.float32
            or ((rows + 7) // 8) * width >= 2**31
            or k != 2048 or out.shape != (rows, k)
            or out.dtype != torch.int32 or not out.is_contiguous()
            or backend not in ("auto", "persistent", "per_row")):
        return False
    ends = (ke - ks).contiguous()
    selector = get_indexer_topk(backend)

    def stock():
        full = score(q, kv, weights, ks, ke, width)
        result = torch.full_like(out, -1)
        selector.forward_prefill(full, None, ends, result, k)
        return full, result

    if mode == "shadow":
        # Verify shared logical row metadata before the score-byte collectives.
        meta = (str(layer_name), rows, width, backend, ks.tolist(), ke.tolist(),
                tuple(q.shape), tuple(weights.shape), tuple(kv[0].shape),
                tuple(kv[1].shape))
        metas = _gather_objects(meta, tp)
        if any(m != metas[0] for m in metas):
            raise RuntimeError("SM80 prefill audit: TP metadata mismatch")
        if not all(0 <= s <= e <= kv[0].shape[0] and e-s <= width
                   for s,e in zip(meta[4],meta[5])):
            raise RuntimeError("SM80 prefill audit: invalid causal ranges")
    first, last, per = row_partition(rows, tp.rank_in_group, tp.world_size)
    ids = torch.full((last-first, k), -1, dtype=torch.int32, device=q.device)
    if first < last:
        local = score(q[first:last], kv, weights[first:last],
                      ks[first:last], ke[first:last], width)
        selector.forward_prefill(local, None, ends[first:last], ids, k)
        flags = certify(local, ends[first:last], ids)
    else:
        local = torch.empty((0, width), dtype=torch.float32, device=q.device)
        flags = torch.empty(0, dtype=torch.bool, device=q.device)
    packet = torch.full((per, k+4), -1, dtype=torch.int32, device=q.device)
    packet[:last-first, :k].copy_(ids)
    packet[:last-first, k].copy_(flags.to(torch.int32))
    gathered = tp.all_gather(packet, dim=0)[:rows]
    fallback = bool((gathered[:, k] != 0).any())
    if mode == "guarded":
        if fallback:
            del local
            full, result = stock()
            out.copy_(result)
        else:
            out.copy_(gathered[:, :k])
        return True

    # Debug-only: full reference on every rank, plus exact comparisons of
    # replicated live score bits and the ACTUAL owner scores. Avoid comparing
    # uninitialized padding outside the causal row.
    full, result = stock()
    lengths = ends.tolist()
    replica_ok = replica_equal(q, tp)
    weight_ok = replica_equal(weights, tp)
    score_ok = True
    for row, n in enumerate(lengths):
        match = replica_equal(full[row, :n], tp)
        score_ok = score_ok and match
    owner_ok = all(same_bits(local[row-first, :lengths[row]],
                             full[row, :lengths[row]])
                   for row in range(first,last))
    valid, ties = row_selection(full, lengths, result)
    proposed = gathered[:, :k].contiguous()
    candidate_valid, candidate_ties = row_selection(full, lengths, proposed)
    sets_ok = unique_sets_equal(result, proposed, ties)
    guard_ok = all(not tie or bool(gathered[row, k])
                   for row,tie in enumerate(ties))
    checks = (replica_ok, weight_ok, score_ok, owner_ok, all(valid),
              all(candidate_valid), candidate_ties == ties, sets_ok, guard_ok)
    reports = _gather_objects(checks, tp)
    ok = all(all(x) for x in reports)
    _emit(tp, dict(kind="prefill", layer=str(layer_name), mode=mode,
                   status="PASS" if ok else "FAIL_PREFILL", rows=rows,
                   width=width, cutoff_ties=sum(ties), fallback=fallback,
                   stock_returned=ok, checks=reports))
    if not ok:
        raise RuntimeError("SM80 prefill audit: exact score/selection mismatch")
    out.copy_(result)
    return True
