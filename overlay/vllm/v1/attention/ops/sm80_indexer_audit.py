# SPDX-License-Identifier: Apache-2.0
"""Eager-only shadow audit. Never replace the rank-local stock selection."""
import json

import torch

AUDIT_MODES = ("rows-guarded", "context-merge", "context-merge-fused",
               "context-merge-balanced", "context-merge-balanced-offset")
_CHUNK_BYTES = 1 << 20


def same_bits(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.contiguous().view(torch.uint8),
                        b.contiguous().view(torch.uint8)))


def replica_equal(tensor, tp):
    """Compare raw bytes with TP rank zero using bounded broadcast scratch."""
    data = tensor.contiguous().view(torch.uint8).reshape(-1)
    ok = True
    for offset in range(0, data.numel(), _CHUNK_BYTES):
        local = data[offset:offset + _CHUNK_BYTES]
        reference = tp.broadcast(local.clone(), src=0)
        # Do not skip any collective after observing an earlier difference.
        equal = torch.equal(local, reference)
        ok = ok and equal
    return ok


def row_selection(scores, ends, ids):
    """Independent exact selection oracle, including padding and ties."""
    k = ids.shape[1]
    valid, ties = [], []
    for row, n in enumerate(ends):
        live = scores[row, :n]
        selected = ids[row]
        good = selected[selected >= 0].to(torch.int64)
        take = min(k, n)
        ok = (not bool(torch.isnan(live).any()) and
              bool((selected >= -1).all()) and good.numel() == take and
              bool((good < n).all()) and good.unique().numel() == take)
        ambiguous = False
        if ok and take:
            expected = live.topk(take, sorted=True).values
            actual = live[good].sort(descending=True).values
            ok = torch.equal(actual, expected)
            if n > k:
                ambiguous = int((live >= expected[-1]).sum()) > k
        valid.append(ok)
        ties.append(ambiguous)
    return valid, ties


def unique_sets_equal(a, b, ties):
    aa = a.sort(dim=1).values
    bb = b.sort(dim=1).values
    return all(tie or torch.equal(aa[row], bb[row])
               for row, tie in enumerate(ties))


def covers_rows(segments, ends):
    """Every nonempty logical interval must cover the live prefix exactly once."""
    by_row = [[] for _ in ends]
    for row, start, count in segments:
        if not 0 <= row < len(ends) or start < 0 or count < 0:
            return False
        if count:
            if start + count > ends[row]:
                return False
            by_row[row].append((start, count))
    for intervals, end in zip(by_row, ends):
        cursor = 0
        for start, count in sorted(intervals):
            if start != cursor:
                return False
            cursor += count
        if cursor != end:
            return False
    return True


class ScoreObserver:
    """Observe actual candidate scorer output before its scratch is reused."""
    def __init__(self, stock, ends):
        self.stock = stock
        self.ends = ends
        self.segments = []
        self.ok = True

    def record(self, scores, start, lengths, first_row=0):
        start = int(start)
        lengths = lengths.reshape(-1).tolist()
        if scores.ndim != 2 or scores.shape[0] != len(lengths):
            self.ok = False
            return
        for offset, count in enumerate(lengths):
            row = first_row + offset
            self.segments.append((row, start, count))
            if (not 0 <= row < len(self.ends) or start < 0 or count < 0 or
                    count > scores.shape[1] or
                    (count and start + count > self.ends[row])):
                self.ok = False
                continue
            if count:
                equal = same_bits(scores[offset, :count],
                                  self.stock[row, start:start+count])
                self.ok = self.ok and equal


def _gather_objects(obj, tp):
    import torch.distributed as dist
    result = [None] * tp.world_size
    dist.all_gather_object(result, obj, group=tp.cpu_group)
    return result


def _emit(tp, report):
    from vllm.logger import init_logger
    if tp.rank_in_group == 0:
        init_logger(__name__).info("SM80_INDEXER_AUDIT %s", json.dumps(report, sort_keys=True))


def shadow_topk(mode, q, cache, weights, lens, table, max_len, indices,
                out, topk_backend, max_seq_len, tp, *, layer_name=None,
                guard_status=None):
    """Full rank-local stock score + actual candidate, then return stock only."""
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton
    from vllm.v1.attention.ops.sm80_tp_indexer import row_ends, sharded_topk

    if mode not in AUDIT_MODES or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SM80 indexer audit requires guarded mode and eager execution")
    batch, next_n = q.shape[:2]
    ends = row_ends(lens, batch, next_n).clamp(max=max_len).contiguous()
    live = ends.tolist()
    # Shape/length consensus precedes every tensor collective, including the
    # candidate path. Physical cache/table shape and page IDs may differ.
    meta = (str(layer_name), mode, tuple(q.shape), str(q.dtype),
            tuple(weights.shape), str(weights.dtype), tuple(lens.shape),
            str(lens.dtype), live, max_len, max_seq_len, topk_backend,
            tuple(out.shape), cache.shape[1], str(cache.dtype))
    metas = _gather_objects(meta, tp)
    report = dict(layer=str(layer_name), mode=mode, rows=out.shape[0],
                  live_lengths=live, context_cap=max_len, stock_returned=False)
    if any(m != metas[0] for m in metas):
        _emit(tp, dict(report, status="FAIL_METADATA"))
        raise RuntimeError("SM80 indexer audit: TP logical metadata differs")

    # Compare actual replicated Q bytes, FP32 head weights, and every live
    # stock score bit. Logical scores are independent of physical page IDs.
    q_ok = replica_equal(q, tp)
    weights_ok = replica_equal(weights, tp)
    stock = fp8_paged_mqa_logits_triton(q, cache, weights, lens, table, max_len, indices)
    score_ok = True
    for row, n in enumerate(live):
        equal = replica_equal(stock[row, :n], tp)
        score_ok = score_ok and equal
    stock_ids = torch.full_like(out, -1)
    topk = get_indexer_topk(topk_backend)
    topk(stock, lens, next_n, stock_ids, out.shape[1], max_seq_len)
    stock_valid, ties = row_selection(stock, live, stock_ids)
    pre = _gather_objects((q_ok, weights_ok, score_ok, all(stock_valid), ties), tp)
    if not all(all(p[:4]) and p[4] == pre[0][4] for p in pre):
        _emit(tp, dict(report, status="FAIL_STOCK_REPLICA_OR_SELECTION", per_rank=pre))
        raise RuntimeError("SM80 indexer audit: stock replica/selection mismatch")

    # The observer sees the actual scored shards, before fallback overwrites
    # any matrix. Candidate output never reaches downstream attention.
    observer = ScoreObserver(stock, live)
    candidate = torch.full_like(out, -1)
    flag = torch.zeros((), device=q.device, dtype=torch.bool)
    handled = sharded_topk(mode, q, cache, weights, lens, table, max_len, indices,
                           candidate, topk_backend, max_seq_len, tp,
                           guard_status=flag, _observer=observer)
    valid, candidate_ties = row_selection(stock, live, candidate)
    local_result = dict(handled=handled, score_bits=observer.ok,
                        segments=observer.segments, valid=all(valid),
                        unique_equal=unique_sets_equal(stock_ids, candidate, ties),
                        fallback=bool(flag), tie_census=candidate_ties == ties)
    results = _gather_objects(local_result, tp)
    coverage = covers_rows([s for p in results for s in p["segments"]], live)
    fallback = results[0]["fallback"]
    ok = coverage and all(p["handled"] and p["score_bits"] and p["valid"] and
                          p["unique_equal"] and p["tie_census"] and
                          p["fallback"] == fallback for p in results)
    ok = ok and (not any(ties) or fallback)
    if not ok:
        _emit(tp, dict(report, status="FAIL_CANDIDATE", ties=ties,
                       coverage=coverage, per_rank=results))
        raise RuntimeError("SM80 indexer audit: candidate mismatch")
    out.copy_(stock_ids)
    if guard_status is not None:
        guard_status.copy_(flag)
    _emit(tp, dict(report, status="PASS", stock_returned=True,
                   q_bits=True, weight_bits=True, stock_score_bits=True,
                   candidate_score_bits=True, coverage=True, ties=ties,
                   fallback=fallback, conservative_fallback=fallback and not any(ties)))
    return True
