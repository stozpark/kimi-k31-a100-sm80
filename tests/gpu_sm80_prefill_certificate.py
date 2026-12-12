"""A100 exact static/dynamic certificate parity and variable-width JIT diagnostic.

Use a fresh TRITON_CACHE_DIR for a cold compilation experiment. This
is component timing, not model TTFT. First calls also include other
one-time runtime costs; do not interpret all cold/warm difference as JIT.
"""
import argparse
import json
import time

import torch

from vllm.v1.attention.ops.sm80_prefill_shard import certify
from vllm.v1.attention.ops.sm80_prefill_shard_kernels import dynamic_certificate, compact_certificate


def fixture(width, device):
    k = 2048
    n = width - 3
    lengths = [0,17,k,n,n,n,n,n,n,n,n,n,n]
    ends = torch.tensor(lengths,dtype=torch.int32,device=device)
    scores = torch.arange(width,dtype=torch.float32,device=device).repeat(len(lengths),1)
    ids = torch.full((len(lengths),k),-1,dtype=torch.int32,device=device)
    for row,count in enumerate(lengths):
        take = min(k,count)
        ids[row,:take] = torch.arange(count-take,count,dtype=torch.int32,device=device)
    cutoff = n-k
    scores[4,cutoff-1] = scores[4,cutoff]
    ids[5,0] = ids[5,1]
    ids[6,0] = 0
    scores[7,0] = float("nan")
    scores[8,n] = float("nan")
    scores[9].fill_(-1)
    scores[9,cutoff-1] = -0.0
    scores[9,cutoff] = 0.0
    scores[9,cutoff+1:n] = torch.arange(1,k,dtype=torch.float32,device=device)
    ids[10,0] = -2
    scores[11,0] = -float("inf")
    scores[11,n-1] = float("inf")
    scores[12].fill_(-1)
    # Positive subnormal cutoff; negative subnormal must not tie with it.
    scores[12,cutoff-1:cutoff+1].view(torch.int32).copy_(
        torch.tensor([-2147483647,1],dtype=torch.int32,device=device))
    scores[12,cutoff+1:n] = torch.arange(1,k,dtype=torch.float32,device=device)
    expected = torch.tensor([False,False,False,False,True,True,True,
                             True,False,True,True,False,False],device=device)
    return scores,ends,ids,expected


def timed(fn,args,repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        result = fn(*args)
    torch.cuda.synchronize()
    return result,(time.perf_counter()-start)*1000/repeats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths",type=int,nargs="+",default=[
        4097,8191,8192,8193,32768,32771,65536,75481,150953,
        262144,524288,978841,1048576])
    p.add_argument("--step",type=int,default=0,help="override widths with chunk-growth sweep")
    p.add_argument("--max-width",type=int,default=262144)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--dynamic-first",action="store_true")
    a=p.parse_args()
    widths=list(range(a.step,a.max_width+1,a.step)) if a.step else a.widths
    if not widths or min(widths)<4096 or max(widths)>1048576 or a.repeats<1:
        p.error("widths must be 4096..1048576")
    device=torch.device("cuda")
    assert torch.cuda.get_device_capability(device)==(8,0)
    torch.ones(1,device=device).add_(1)
    torch.cuda.synchronize()
    functions=[("static",certify),("dynamic",dynamic_certificate),("compact",compact_certificate)]
    if a.dynamic_first:
        functions[0],functions[1]=functions[1],functions[0]
    totals={}
    for width in widths:
        *args,expected=fixture(width,device)
        measurements={}
        for name,fn in functions:
            cold,cold_ms=timed(fn,args,1)
            warm,warm_ms=timed(fn,args,a.repeats)
            assert torch.equal(cold,expected) and torch.equal(warm,expected),(width,name,cold.tolist())
            measurements[name]=dict(first_ms=cold_ms,warm_ms=warm_ms)
            totals[name]=totals.get(name,0)+cold_ms
        print(json.dumps(dict(width=width,tiles=(width+4095)//4096,
                              measurements=measurements,gate="PASS_EXACT_CERTIFICATE")),flush=True)
    print(json.dumps(dict(widths=len(widths),first_call_sum_ms=totals,
                         component_gate="PASS_DYNAMIC_CERTIFICATE",
                         deployment_gate="PENDING_REAL_MODEL")),flush=True)


if __name__=="__main__":
    main()
