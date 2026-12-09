#!/usr/bin/env python3
"""Run inside the patched A100 vLLM environment; no model weights needed."""
import os
import torch
from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton as op

def run(b,n,h,d,bs,length,mapping,flat_lengths=False):
    rows=b*n
    pages=(length+bs-1)//bs
    nb=pages*2
    q=torch.randn((b,n,h,d),device="cuda").to(torch.float8_e4m3fn)
    keys=torch.randn((nb,bs,d),device="cuda").to(torch.float8_e4m3fn)
    scales=torch.rand((nb,bs),device="cuda",dtype=torch.float32)+.1
    cache=torch.empty((nb,bs,d+4),device="cuda",dtype=torch.uint8)
    raw=cache.view(nb,-1)
    raw[:,:bs*d].copy_(keys.view(torch.uint8).reshape(nb,-1))
    raw[:,bs*d:].copy_(scales.view(torch.uint8).reshape(nb,-1))
    weights=torch.rand((rows,h),device="cuda",dtype=torch.float32)
    table=torch.arange(nb,device="cuda",dtype=torch.int32).view(2,pages)
    table[1,1]=-1
    idx=None if mapping is None else torch.tensor(mapping,device="cuda",dtype=torch.int32)
    lens=torch.full((b,),length,device="cuda",dtype=torch.int32)
    if not flat_lengths:
        lens=lens[:,None]-torch.arange(n-1,-1,-1,device="cuda",dtype=torch.int32)[None,:]
        lens=lens.contiguous()
    def calc(flag):
        os.environ["KIMI_SM80_MQA_PAIR"]=str(flag)
        return op(q,cache,weights,lens,table,length,idx)
    def compare(a,z):
        live=(lens[:,None]-torch.arange(n-1,-1,-1,device="cuda")[None,:]) if lens.ndim==1 else lens
        mask=torch.arange(length,device="cuda")[None,:]<live.reshape(-1,1)
        torch.testing.assert_close(a[mask],z[mask],rtol=2e-4,atol=2e-3)
        k=min(128,length)
        aa=a.masked_fill(~mask,float("-inf"))
        zz=z.masked_fill(~mask,float("-inf"))
        # Exact top-k set when cutoff has a strict margin over the measured error.
        for i in range(rows):
            finite=torch.isfinite(aa[i])
            if int(finite.sum())<=k: continue
            v,ix=aa[i].topk(k+1)
            error=(aa[i,finite]-zz[i,finite]).abs().max()
            if v[k-1]-v[k]>2*error:
                assert torch.equal(ix[:k].sort().values,zz[i].topk(k).indices.sort().values)
    ref=calc(0)
    cand=calc(1)
    compare(ref,cand)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured=calc(1)
    lens.sub_(31)
    if idx is not None:
        idx.copy_(idx.flip(0))
    ref=calc(0)
    g.replay()
    compare(ref,captured)
    def time(flag):
        calc(flag)
        torch.cuda.synchronize()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100): calc(flag)
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*10
    print(dict(b=b,n=n,h=h,d=d,length=length,stock_us=time(0),pair_us=time(1)),flush=True)

if __name__=="__main__":
    assert torch.cuda.get_device_capability()==(8,0)
    torch.manual_seed(2027)
    for length in (4096,32768):
        for h in (16,32,64):
            run(1,5,h,128,64,length,None,True)
            run(1,8,h,128,64,length,None)
            run(5,1,h,128,64,length,[0,0,1,1,-1])
            run(2,3,h,128,64,length,None)
    print("paired MQA parity passed")
