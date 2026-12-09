#!/usr/bin/env python3
"""Select a measured common MMA config; never enable it from partial results."""
import argparse
import itertools
import json
import math
from pathlib import Path


def select(report, min_gain=1.03):
    if report.get("schema") != 1 or report.get("status") != "mma_component_checks_passed":
        raise ValueError("complete MMA component report required")
    if not math.isfinite(min_gain) or min_gain < 1:
        raise ValueError("min-gain must be >=1")
    c = report["coverage"]
    expected = {
        (k,n,m,qdq,mode,routing,c["experts"],c["topk"])
        for (k,n),m,qdq,mode,routing in itertools.product(
            c["shapes"],c["rows"],c["qdq"],c["modes"],c["routing"])
    }
    declared = {tuple(v) for v in c["configs"]}
    if not expected or not declared:
        raise ValueError("empty declared coverage")
    configs = {}
    for row in report["results"]:
        key = tuple(row[x] for x in ("k","n","m","qdq","mode","routing","experts","topk"))
        cfg = tuple(row["config"])
        if key not in expected or cfg not in declared:
            raise ValueError("unexpected result")
        by_case = configs.setdefault(cfg,{})
        if key in by_case:
            raise ValueError("duplicate result")
        fields = ("stock_hot_us","vector_hot_us","mma_hot_us",
                  "stock_cold_us","vector_cold_us","mma_cold_us")
        vals = [row[f] for f in fields]
        error = row.get("max_relative_error",float("inf"))
        if (not row.get("mma_ptx") or not all(math.isfinite(x) and x > 0 for x in vals)
                or not math.isfinite(error) or not 0 <= error < .035
                or row.get("cold_selected_bytes",0) < 96*2**20):
            raise ValueError("unqualified timing or parity")
        sh,vh,mh,sc,vc,mc = vals
        by_case[key] = min(sh/mh,vh/mh,sc/mc,vc/mc)
    candidates = [
        (min(scores.values()),cfg)
        for cfg,scores in configs.items() if set(scores)==expected
    ]
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < min_gain:
        return None
    score,cfg = candidates[0]
    flags = ["--mma-n",str(cfg[0]),"--mma-k",str(cfg[1]),
             "--mma-split-w13",str(cfg[2]),"--mma-split-w2",str(cfg[3]),
             "--mma-warps",str(cfg[4])]
    return dict(config=cfg,worst_case_gain=score,cases=len(expected),
                launcher_flags=flags,scope=c)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--min-gain",type=float,default=1.03)
    a=p.parse_args()
    result=select(json.loads(a.report.read_text()),a.min_gain)
    print(json.dumps(dict(winner=result,
                         warning="Applies only to tested shapes/routing/dtypes; no production or end-to-end qualification."),
                     indent=2))


if __name__=="__main__":
    main()
