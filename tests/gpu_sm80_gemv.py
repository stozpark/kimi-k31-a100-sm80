#!/usr/bin/env python3
"""Select GEMV only after independent FP32 parity and graph latency wins."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F
from vllm.triton_utils import triton
from vllm.models.kimi_k3.nvidia.ops import sm80_gemv

SHAPES=[(6288,7168),(3216,7168),(3584,7168),(7168,3584),(7168,1536),
        (7168,768),(8448,7168),(7168,4224),(2304,1536),(1152,1536),
        (4096,7168),(6208,7168),(6400,1536),(5248,1536)]

def graph_latency(fn,weights,x):
    for w in weights:
        fn(x,w)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for w in weights:
            fn(x,w)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    vals=[]
    for _ in range(7):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            graph.replay()
        end.record(); end.synchronize()
        vals.append(start.elapsed_time(end)*1000/(20*len(weights)))
    return statistics.median(vals)

def sweep(n,k):
    # Cycle disjoint weights to avoid reporting a completely L2-hot GEMV.
    copies=max(2,min(16,math.ceil((96*2**20)/(2*n*k))))
    if copies*2*n*k<80*2**20:
        return None,[]
    x=torch.randn(1,k,device="cuda",dtype=torch.bfloat16)
    weights=[(torch.randn(n,k,device="cuda",dtype=torch.bfloat16)/math.sqrt(k)).contiguous()
             for _ in range(copies)]
    refs=[F.linear(x.float(),w.float()).to(torch.bfloat16) for w in weights[:2]]
    baseline=graph_latency(F.linear,weights,x)
    scores=[]
    for cfg in itertools.product((4,8,16),(128,256,512),(1,2,4,8)):
        fn=lambda a,b:sm80_gemv.gemv(a,b,cfg)
        try:
            for w,ref in zip(weights,refs):
                torch.testing.assert_close(fn(x,w),ref,rtol=.025,atol=.02)
            us=graph_latency(fn,weights,x)
        except (AssertionError,RuntimeError) as exc:
            scores.append({"config":cfg,"error":str(exc)[:200]})
            continue
        scores.append({"config":cfg,"us":us,"baseline_us":baseline})
    ok=[s for s in scores if "us" in s]
    best=min(ok,key=lambda s:s["us"],default=None)
    if best is None or best["us"]>baseline*.90:
        return None,scores
    # A held-out input and weights must also pass. Confirm performance again.
    x2=torch.randn_like(x)
    for w in weights[-2:]:
        torch.testing.assert_close(sm80_gemv.gemv(x2,w,best["config"]),
                                   F.linear(x2.float(),w.float()).to(torch.bfloat16),
                                   rtol=.025,atol=.02)
    ref_us=graph_latency(F.linear,weights,x2)
    test_us=graph_latency(lambda a,b:sm80_gemv.gemv(a,b,best["config"]),weights,x2)
    return best["config"] if test_us<=ref_us*.90 else None,scores

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="reports/gemv-plan.json")
    p.add_argument("--shapes",nargs="+",help="NxK; omit for common TP8/16 shapes")
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert (torch.version.cuda or "").startswith("13.")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    shapes=[tuple(map(int,s.lower().split("x"))) for s in a.shapes] if a.shapes else SHAPES
    winners={}; evidence={}
    for n,k in shapes:
        key=f"{n}x{k}"
        best,results=sweep(n,k)
        evidence[key]=results
        if best is not None:
            winners[key]=best
        print(key,best,flush=True)
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    payload={"schema":1,"device_capability":[8,0],"gpu":torch.cuda.get_device_name(),
             "torch":torch.__version__,"cuda":torch.version.cuda,"triton":triton.__version__,
             "kernel_sha256":hashlib.sha256(Path(sm80_gemv.__file__).read_bytes()).hexdigest(),
             "winners":winners,"evidence":evidence}
    path.write_text(json.dumps(payload,indent=2))

if __name__=="__main__":
    with torch.inference_mode():
        main()
