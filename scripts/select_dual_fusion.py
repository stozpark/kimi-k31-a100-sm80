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
    p.add_argument("--experts",type=int,default=64)
    p.add_argument("--global-experts",type=int)
    p.add_argument("--topk",type=int,default=16)
    p.add_argument("--heads",type=int,choices=[6,12],required=True)
    p.add_argument("--width",type=int,default=5)
    p.add_argument("--layout",choices=["SD","DS","both"],default="both")
    p.add_argument("--requests",type=int,nargs="+",default=[1,2])
    p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--plan-out",type=Path,default=Path("reports/fusion-plan.json"))
    a=p.parse_args()
    if a.min_gain<1. or not all(1<=m<=8 for m in a.rows):
        p.error("require >=1 gain and rows 1..8")
    data=json.loads(a.report.read_text())
    if data.get("status")!="component_checks_passed" or data.get("schema")!=2 or not data.get("runtime"):
        p.error("report is not a completed fingerprinted hot/cold parity sweep")
    k,n=map(int,a.moe_shape.lower().split("x"))
    qdq=[False,True] if a.qdq=="both" else [a.qdq=="on"]
    ge=a.experts if a.moe_mode=="tp" else (a.global_experts or 2*a.experts)
    mr=[r for r in data["results"] if r.get("op")=="moe" and
        (r["k"],r["n"],r.get("mode"),r.get("experts"),r.get("global_experts"),r.get("topk"))==
        (k,n,a.moe_mode,a.experts,ge,a.topk) and r.get("cold_min_bytes",0)>=96*2**20]
    m=choose(mr,set(itertools.product(a.rows,qdq)),
             lambda r:(r["m"],r["qdq"]),lambda r:tuple(r["config"]),a.min_gain)
    kr=[r for r in data["results"] if r.get("op")=="kda" and
        (r["heads"],r["width"])==(a.heads,a.width)]
    layouts=["SD","DS"] if a.layout=="both" else [a.layout]
    d=choose(kr,set(itertools.product(a.requests,layouts)),
             lambda r:(r["requests"],r["layout"]),
             lambda r:(r["v_tile"],r["prep_mode"]),a.min_gain)
    plan=dict(schema=1,runtime=data["runtime"],moe=None,kda=None)
    flags=[]
    if m:
        bn,bk,rg=m["config"]
        plan["moe"]=dict(shape=[k,n],routing=[a.experts,ge,a.topk],rows=a.rows,qdq=qdq,mode=a.moe_mode,config=[bn,bk,rg])
        flags+=["--fused-moe"]
    if d:
        bv,prep=d["config"]
        plan["kda"]=dict(heads=a.heads,width=a.width,requests=a.requests,layouts=layouts,config=[bv,prep])
        flags+=["--fused-kda-verify"]
    a.plan_out.parent.mkdir(parents=True,exist_ok=True)
    a.plan_out.write_text(json.dumps(plan,indent=2)+"\n")
    if flags:
        flags+=["--fusion-plan",str(a.plan_out)]
    print(json.dumps(dict(moe=m,kda=d,launcher_args=flags,
                 shell=shlex.join(flags),warning="Component winner only; compare full-model C1 TPOT and quality."),indent=2))
if __name__=="__main__":
    main()
