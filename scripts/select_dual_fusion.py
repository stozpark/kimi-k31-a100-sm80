#!/usr/bin/env python3
"""Choose only parity-passing, measured component winners for a specified layout."""
import argparse
import itertools
import json
import math
from pathlib import Path
import shlex

def choose(records,required,key,config_key,min_gain):
    # A single configuration must win every requested case, not merely one.
    by={}
    for r in records:
        case=key(r)
        if case not in required:
            continue
        c=config_key(r)
        speed=r.get("speedup")
        if not isinstance(speed,(float,int)) or not math.isfinite(speed) or speed<=0:
            continue
        by.setdefault(c,{}).setdefault(case,[]).append(speed)
    candidates=[]
    for config,cases in by.items():
        if required!=set(cases):
            continue
        gains=[min(v) for v in cases.values()]
        if min(gains)>=min_gain:
            candidates.append((math.exp(sum(math.log(x) for x in gains)/len(gains)),min(gains),config))
    if not candidates:
        return None
    mean,worst,c=max(candidates)
    return {"config":c,"geomean_speedup":mean,"worst_speedup":worst}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--moe-shape",required=True,help="KxN local shape; match actual packed model")
    p.add_argument("--rows",type=int,nargs="+",default=[1,5])
    p.add_argument("--qdq",choices=["on","off","both"],default="both")
    p.add_argument("--moe-mode",choices=["tp","ep"],default="tp")
    p.add_argument("--heads",type=int,choices=[6,12],required=True)
    p.add_argument("--width",type=int,default=5)
    p.add_argument("--layout",choices=["SD","DS","both"],default="both")
    p.add_argument("--requests",type=int,nargs="+",default=[1,2])
    p.add_argument("--min-gain",type=float,default=1.05)
    a=p.parse_args()
    if a.min_gain<1. or not all(1<=m<=8 for m in a.rows):
        p.error("require >=1 gain and rows 1..8")
    data=json.loads(a.report.read_text())
    if data.get("status")!="component_checks_passed":
        p.error("report is not a completed parity sweep")
    k,n=map(int,a.moe_shape.lower().split("x"))
    qdq=[False,True] if a.qdq=="both" else [a.qdq=="on"]
    mr=[r for r in data["results"] if r.get("op")=="moe" and
        (r["k"],r["n"],r.get("mode"))==(k,n,a.moe_mode)]
    m=choose(mr,set(itertools.product(a.rows,qdq)),
             lambda r:(r["m"],r["qdq"]),lambda r:tuple(r["config"]),a.min_gain)
    kr=[r for r in data["results"] if r.get("op")=="kda" and
        (r["heads"],r["width"])==(a.heads,a.width)]
    layouts=["SD","DS"] if a.layout=="both" else [a.layout]
    d=choose(kr,set(itertools.product(a.requests,layouts)),
             lambda r:(r["requests"],r["layout"]),
             lambda r:(r["v_tile"],r["prep_mode"]),a.min_gain)
    flags=[]
    if m:
        bn,bk,rg=m["config"]
        flags+=["--fused-moe","--moe-tile-n",str(bn),"--moe-tile-k",str(bk),
                "--moe-route-group",str(rg)]
    if d:
        bv,prep=d["config"]
        flags+=["--fused-kda-verify","--kda-v-tile",str(bv),"--kda-prep",prep]
    print(json.dumps(dict(moe=m,kda=d,launcher_args=flags,
                 shell=shlex.join(flags),warning="Component winner only; compare full-model C1 TPOT and quality."),indent=2))
if __name__=="__main__":
    main()
