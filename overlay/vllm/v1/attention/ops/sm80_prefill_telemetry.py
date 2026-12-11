# SPDX-License-Identifier: Apache-2.0
"""Opt-in diagnostics; no approximate score or selection paths."""
import atexit
import json
import os
import time
from collections import defaultdict


def parse_scope(raw):
    if raw == "off":
        return None
    try:
        limit, low, high = map(int, raw.split(":"))
    except (TypeError, ValueError):
        raise ValueError("audit scope must be LIMIT:MIN_WIDTH:MAX_WIDTH") from None
    if not 1 <= limit <= 1000000 or not 1 <= low <= high <= 2**30:
        raise ValueError("invalid audit scope bounds")
    return limit, low, high


def audit_decision(counts, layer, rows, width, limit, low, high):
    """Pure decision, per-layer budget over this worker lifetime."""
    n = counts.get(layer, 0)
    if not low <= width <= high:
        return False, n, "width"
    if limit and n >= limit:
        return False, n, "budget"
    counts[layer] = n + 1
    return True, n, "sample"


_audit_counts = {}


def select_shadow(tp, layer, rows, width, limit, low, high):
    # Every participating TP rank must make the SAME choice before any
    # candidate score collective. This CPU exchange is diagnostic only.
    from vllm.v1.attention.ops.sm80_indexer_audit import _gather_objects
    selected, n, reason = audit_decision(
        _audit_counts, str(layer), rows, width, limit, low, high)
    decision = (str(layer), rows, width, limit, low, high, n, selected, reason)
    reports = _gather_objects(decision, tp)
    if any(x != decision for x in reports):
        raise RuntimeError("SM80 bounded shadow dispatch mismatch across TP ranks")
    return selected, reason


class WindowStats:
    """Cumulative bounded histograms, one copy per TP group (rank zero)."""
    def __init__(self, stage, rank, mode, *, emit, every=512, run=None):
        self.stage, self.rank, self.mode = stage, rank, mode
        self.emit, self.every = emit, every
        self.run = run or f"{os.getpid()}-{time.time_ns()}"
        self.total = 0
        self.bins = defaultdict(lambda: dict(
            windows=0, rows=0, allocated_pairs=0, live_pairs=0,
            live_windows=0, rejected_rows=0, recomputed_rows=0,
            rows_min=None, rows_max=0, width_min=None, width_max=0))
        self.last_flush = 0

    def add(self, layer, rows, width, route, reason, *, live=None,
            rejected=0, recomputed=0):
        if rows < 1 or width < 1 or not 0 <= rejected <= rows or not 0 <= recomputed <= rows:
            raise ValueError("invalid prefill diagnostic counts")
        if live is not None and not 0 <= live <= rows*width:
            raise ValueError("invalid live pair count")
        key = (str(layer), route, reason, (rows-1).bit_length(),
               (width-1).bit_length())
        x = self.bins[key]
        x["windows"] += 1
        x["rows"] += rows
        x["allocated_pairs"] += rows*width
        if live is not None:
            x["live_pairs"] += live
            x["live_windows"] += 1
        x["rejected_rows"] += rejected
        x["recomputed_rows"] += recomputed
        x["rows_min"] = rows if x["rows_min"] is None else min(x["rows_min"],rows)
        x["rows_max"] = max(x["rows_max"],rows)
        x["width_min"] = width if x["width_min"] is None else min(x["width_min"],width)
        x["width_max"] = max(x["width_max"],width)
        self.total += 1
        if self.total-self.last_flush >= self.every:
            self.flush()

    def flush(self):
        if self.total == self.last_flush:
            return
        records = [dict(layer=k[0], route=k[1], reason=k[2],
                        rows_log2=k[3], width_log2=k[4], **v)
                   for k,v in sorted(self.bins.items())]
        self.emit(dict(schema=1, run=self.run, stage=self.stage, rank=self.rank,
                       mode=self.mode, windows=self.total, bins=records))
        self.last_flush = self.total


_stats = None


def record_window(layer, rows, width, ks, ke, outcome, mode):
    """Only SM80 dense FP32 prefill branch; never counts other backends."""
    global _stats
    if mode == "off":
        return
    from vllm.distributed import get_pp_group, get_tp_group
    tp = get_tp_group()
    if tp.rank_in_group != 0:
        return
    if _stats is None:
        from vllm.logger import init_logger
        logger = init_logger(__name__)
        _stats = WindowStats(
            get_pp_group().rank_in_group, tp.rank, mode,
            emit=lambda report: logger.info(
                "SM80_PREFILL_WINDOW_STATS %s",json.dumps(report,sort_keys=True)))
        atexit.register(flush_window_stats)
    # The optional live mode deliberately synchronizes a scalar. Shape mode
    # performs no device reads; it is still debug-only due to Python logging.
    live = None
    if mode == "live":
        import torch
        live = int((ke.to(torch.int64)-ks.to(torch.int64)).clamp(0,width).sum().item())
    _stats.add(layer,rows,width,outcome.get("route","stock"),
               outcome.get("reason","unspecified"),live=live,
               rejected=outcome.get("rejected_rows",0),
               recomputed=outcome.get("recomputed_rows",0))


def flush_window_stats():
    if _stats is not None:
        _stats.flush()
