#!/usr/bin/env python3
"""Model C1 dense prefill window coverage; never claim measured dispatch.

Assumes one uncompressed request, empty prefix cache, contiguous causal
positions, full scheduled chunks up to batch_tokens, no fused MQA/Top-K.
Matches the pinned dense_logits_rows formula and single-request chunk split.
"""
import argparse
import json
from collections import Counter


def guarded_shape(rows, width):
    return 16 <= rows <= 128 and 262144 <= width <= 1048576


def local_pair_shape(rows, width):
    return 2 <= rows <= 12288 and 262144 <= width <= 1048576 and rows*width < 2**31


def windows(length, batch_tokens, budget_bytes):
    if any(type(x) is not int or x <= 0 for x in (length, batch_tokens, budget_bytes)):
        raise ValueError("positive integer length, batch_tokens and budget required")
    if length > 1048576:
        raise ValueError("model covers the configured 1M context only")
    for before in range(0, length, batch_tokens):
        width = min(before + batch_tokens, length)
        cap = max(1, budget_bytes // (4 * width))
        for lo in range(before, width, cap):
            hi = min(lo + cap, width)
            rows = hi-lo
            yield dict(width=width, rows=rows, first_live=lo+1, last_live=hi,
                       live_pairs=rows*(lo+1+hi)//2, allocated_pairs=rows*width)


def summarize(length, batch_tokens, budget_bytes):
    totals = Counter()
    shapes = Counter()
    for w in windows(length,batch_tokens,budget_bytes):
        rows,width = w["rows"],w["width"]
        g,l = guarded_shape(rows,width),local_pair_shape(rows,width)
        totals.update(windows=1, rows=rows, live_pairs=w["live_pairs"],
                      allocated_pairs=w["allocated_pairs"],
                      guarded_windows=int(g), local_pair_windows=int(l),
                      guarded_live_pairs=w["live_pairs"] if g else 0,
                      local_pair_live_pairs=w["live_pairs"] if l else 0)
        if width == length:
            shapes[rows] += 1
    assert totals["rows"] == length and totals["live_pairs"] == length*(length+1)//2
    return dict(length=length,batch_tokens=batch_tokens,budget_bytes=budget_bytes,
                **dict(totals), final_full_window_rows=max(1,budget_bytes//(4*length)),
                final_window_shapes=dict(sorted(shapes.items())),
                guarded_live_fraction=totals["guarded_live_pairs"]/totals["live_pairs"],
                local_pair_live_fraction=totals["local_pair_live_pairs"]/totals["live_pairs"],
                status="MODELED_NOT_MEASURED")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths",type=int,nargs="+",default=[75481,150953,978841,1048576])
    p.add_argument("--batch-tokens",type=int,default=4096)
    p.add_argument("--budget-mib",type=int,default=512)
    a=p.parse_args()
    result=[summarize(n,a.batch_tokens,a.budget_mib*1024**2) for n in a.lengths]
    print(json.dumps(dict(results=result,warning="Assumed scheduler and dense logits budget; use actual window logs to establish coverage."),indent=2))


if __name__ == "__main__":
    main()
