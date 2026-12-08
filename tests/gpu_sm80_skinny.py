#!/usr/bin/env python3
"""Measure CuTe plans including DSpark verification widths; no fabricated winners."""
import argparse
from dataclasses import asdict
import itertools
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from gpu_sm80_gemv import SHAPES, graph_latency
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm as sg
from vllm.models.kimi_k3.nvidia.ops.sm80_skinny_plan import fingerprint

def configs(m,n,k):
    seen=set()
    # Prefer small legal configs before the wide/vectorized variants.
    guesses=[sg.shape_dynamic_skinny_gemm._config(m,n,k)]
    guesses.extend(sg.SkinnyGemmConfig(m,b,o,u,vector_width=v,static_k=k)
                   for b,o,u,v in ((64,2,2,4),(128,2,1,4),(128,4,2,4),
                    (224,2,2,8),(224,3,2,8),(32,4,2,4),(64,4,4,4),
                    (160,2,2,2),(192,2,2,2),(256,2,1,4)))
    for c in guesses:
        if c not in seen and n%c.outputs_per_block==0 and k%(c.block_size*c.vector_width)==0:
            seen.add(c); yield c

def check(fn,x,weights):
    for w in weights:
        ref=F.linear(x.float(),w.float()).to(torch.bfloat16)
        got=fn(x,w)
        torch.testing.assert_close(got,ref,rtol=.025,atol=.02)
        # Do not accept a worse error than the existing BF16 linear beyond one
        # BF16 rounding step at this normalized synthetic scale.
        e=(got.float()-ref.float()).abs().max()
        old=(F.linear(x,w).float()-ref.float()).abs().max()
        assert e.item()<=old.item()+.016

def sweep(m,n,k):
    copies=max(2,min(16,math.ceil(96*2**20/(2*n*k))))
    if copies*2*n*k<80*2**20:
        return None,[]
    x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
    weights=[(torch.randn(n,k,device="cuda",dtype=torch.bfloat16)/math.sqrt(k)).contiguous()
             for _ in range(copies)]
    hot=graph_latency(F.linear,weights[:1],x)
    cold=graph_latency(F.linear,weights,x)
    records=[]
    for c in configs(m,n,k):
        fn=lambda a,b:sg.shape_dynamic_skinny_gemm(a,b,c)
        try:
            check(fn,x,weights[:2])
            h=graph_latency(fn,weights[:1],x)
            v=graph_latency(fn,weights,x)
            records.append(dict(config=asdict(c),hot_us=h,cold_us=v,baseline_hot=hot,baseline_cold=cold))
        except Exception as exc:
            # A failed CUDA context must abort, not silently select a winner.
            if "illegal memory access" in str(exc).lower() or "device-side assert" in str(exc).lower():
                raise
            records.append(dict(config=asdict(c),error=str(exc)[:400]))
    winners=[r for r in records if "cold_us" in r and r["hot_us"]<=.95*hot and r["cold_us"]<=.95*cold]
    best=min(winners,key=lambda r:r["cold_us"],default=None)
    if best is None:
        return None,records
    c=sg.SkinnyGemmConfig(**best["config"])
    fn=lambda a,b:sg.shape_dynamic_skinny_gemm(a,b,c)
    x2=torch.randn_like(x)
    check(fn,x2,weights[-2:])
    if graph_latency(fn,weights,x2)>.95*graph_latency(F.linear,weights,x2):
        return None,records
    return asdict(c),records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",nargs="+",type=int,default=[1,4,5,6,8])
    p.add_argument("--shapes",nargs="+",help="NxK; defaults to target TP8/16 shapes")
    p.add_argument("--out",default="reports/skinny-plan.json")
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert (torch.version.cuda or "").startswith("13.")
    assert sg.shape_dynamic_skinny_gemm.is_available()
    assert all(1<=m<=16 for m in a.rows)
    torch.manual_seed(256)
    torch.backends.cuda.matmul.allow_tf32=False
    shapes=[tuple(map(int,s.lower().split("x"))) for s in a.shapes] if a.shapes else SHAPES
    winners={}; evidence={}
    for m,(n,k) in itertools.product(a.rows,shapes):
        key=f"{m}x{n}x{k}"
        winner,records=sweep(m,n,k)
        if winner is not None:
            winners[key]=winner
        evidence[key]=records
        print(key,winner,flush=True)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(schema=1,runtime=fingerprint(),winners=winners,evidence=evidence),indent=2))
if __name__=="__main__":
    with torch.inference_mode():
        main()
