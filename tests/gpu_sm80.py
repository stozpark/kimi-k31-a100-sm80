#!/usr/bin/env python3
"""Physical A100 component checks and decode-kernel tuning; no checkpoint needed."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics

import torch

def encode(x):
    return x.float().cpu().clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8).cuda().view(torch.float8_e4m3fn)

def decode(x):
    return x.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float().cuda()

def latency(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    values=[]
    for _ in range(30):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(); fn(); end.record(); end.synchronize()
        values.append(start.elapsed_time(end)*1000)
    return statistics.median(values)

def quant_checks():
    from vllm.models.kimi_k3.nvidia.ops.dsa_indexer import indexer_q_quant_fold_weights,indexer_k_norm_quant_insert
    x=torch.randn(7,32,128,device="cuda",dtype=torch.bfloat16)
    w=torch.randn(7,32,device="cuda",dtype=torch.bfloat16)
    scale=(x.float().abs().amax(-1).clamp_min(1e-10)/448).log2().ceil().exp2()
    q,weights=indexer_q_quant_fold_weights(x,w,.125,32)
    torch.testing.assert_close(q.view(torch.uint8),encode(x.float()/scale[...,None]).view(torch.uint8),rtol=0,atol=0)
    torch.testing.assert_close(weights,w.float()*scale*.125,rtol=1e-6,atol=1e-8)
    b,d=64,128
    storage=torch.full((3,b*(d+4)+256),17,device="cuda",dtype=torch.uint8)
    cache=storage[:,:b*(d+4)].view(3,b,d+4)
    k=torch.randn(3,d,device="cuda",dtype=torch.bfloat16)
    nw=torch.ones(d,device="cuda"); nb=torch.zeros_like(nw)
    slots=torch.tensor([0,65,-1],device="cuda",dtype=torch.int64)
    topk=torch.zeros(3,2048,device="cuda",dtype=torch.int32)
    indexer_k_norm_quant_insert(k,nw,nb,1e-5,slots,cache,topk,3)
    assert (topk==-1).all().item()
    y=torch.nn.functional.layer_norm(k.float(),(d,),nw,nb,1e-5).to(torch.bfloat16).float()
    ks=(y.abs().amax(-1).clamp_min(1e-4)/448).log2().ceil().exp2()
    expected=encode(y/ks[:,None]).view(torch.uint8)
    for i,(page,offset) in enumerate(((0,0),(1,1))):
        torch.testing.assert_close(storage[page,offset*d:(offset+1)*d],expected[i],rtol=0,atol=0)
        got=storage[page,b*d+offset*4:b*d+(offset+1)*4].view(torch.float32)
        torch.testing.assert_close(got,ks[i:i+1],rtol=0,atol=0)
    assert (storage[2]==17).all().item()
    assert (storage[:,b*(d+4):]==17).all().item()

def mqa_sweep(context,rows):
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton,fp8_mqa_logits_triton
    b,d,h=64,128,32
    pages=math.ceil(context/b)
    perm=torch.randperm(pages,device="cuda")
    k=encode(torch.randn(pages,b,d,device="cuda"))
    scale=torch.exp2(torch.randint(-4,3,(pages,b),device="cuda").float())
    backing=torch.zeros(pages,b*(d+4)+256,device="cuda",dtype=torch.uint8)
    backing[:,:b*d]=k.view(torch.uint8).reshape(pages,b*d)
    backing[:,b*d:b*(d+4)]=scale.contiguous().view(torch.uint8).reshape(pages,b*4)
    cache=backing[:,:b*(d+4)].view(pages,b,d+4)
    q=encode(torch.randn(1,rows,h,d,device="cuda"))
    w=torch.randn(rows,h,device="cuda")/h
    lengths=torch.arange(context-rows+1,context+1,device="cuda",dtype=torch.int32).view(1,rows)
    table=perm.to(torch.int32).view(1,-1)
    actual_k=decode(k)[perm].reshape(-1,d)
    actual_s=scale[perm].reshape(-1)
    ref=((decode(q).view(rows,h,d)@actual_k.T).clamp_min(0)*w[:,:,None]).sum(1)*actual_s
    result=[]
    try:
        for ctas in (2,4,6,8,12,16):
            os.environ["KIMI_SM80_MQA_CTAS_PER_SM"]=str(ctas)
            fn=lambda:fp8_paged_mqa_logits_triton(q,cache,w,lengths,table,context)
            got=fn()
            for i in range(rows):
                length=context-rows+1+i
                torch.testing.assert_close(got[i,:length],ref[i,:length],rtol=3e-3,atol=3e-3)
                count=min(length,2048)
                cutoff=ref[i,:length].topk(count).values[-1]
                chosen=got[i,:length].topk(count).indices
                assert (ref[i,chosen]>=cutoff-(.003*cutoff.abs()+.003)).all().item()
            result.append(dict(op="mqa",context=context,rows=rows,ctas_per_sm=ctas,median_us=latency(fn)))
    finally:
        os.environ.pop("KIMI_SM80_MQA_CTAS_PER_SM",None)
    ks=torch.arange(rows,device="cuda",dtype=torch.int32)
    ke=torch.full((rows,),context,device="cuda",dtype=torch.int32)
    pre=fp8_mqa_logits_triton(q.reshape(rows,h,d),(encode(actual_k),actual_s),w,ks,ke,context)
    for i in range(rows):
        torch.testing.assert_close(pre[i,:context-i],ref[i,i:context],rtol=3e-3,atol=3e-3)
    invalid=table.clone(); invalid[0,0]=-1
    bad=fp8_paged_mqa_logits_triton(q,cache,w,lengths,invalid,context)
    assert torch.isneginf(bad[:,:b]).all().item()
    invalid_req=torch.full((rows,),table.shape[0],device="cuda",dtype=torch.int32)
    invalid_req[0]=-1
    bad=fp8_paged_mqa_logits_triton(q,cache,w,lengths,table,context,indices=invalid_req)
    for i in range(rows):
        assert torch.isneginf(bad[i,:context-rows+1+i]).all().item()
    return result

def mla_sweep(heads,rows,context):
    from vllm.v1.attention.ops.triton_mla_sparse import triton_mla_sparse_fwd
    d=512; count=min(2048,context)
    kv=torch.randn(context,d,device="cuda",dtype=torch.bfloat16)
    q=torch.randn(rows,heads,d,device="cuda",dtype=torch.bfloat16)
    ids=torch.stack([torch.randperm(context,device="cuda")[:count] for _ in range(rows)]).to(torch.int32)
    ids[:,-2:]=torch.tensor([-1,context+1],device="cuda",dtype=torch.int32)
    valid=(ids>=0)&(ids<context)
    gather=kv[ids.clamp(0,context-1).long()].float()
    score=torch.einsum("rhd,rkd->rhk",q.float(),gather)/math.sqrt(d)
    score=score.masked_fill(~valid[:,None,:],float("-inf"))
    expected=torch.einsum("rhk,rkd->rhd",score.softmax(-1),gather)
    result=[]
    try:
        for split in (1,2,4,8,16,32):
            for vec in ((0,1) if split>1 else (0,)):
                os.environ["KIMI_SM80_MLA_VECTOR_REDUCE"]=str(vec)
                fn=lambda:triton_mla_sparse_fwd(q,kv,ids,sm_scale=1/math.sqrt(d),return_lse=True,num_kv_splits=split)
                out,lse=fn()
                torch.testing.assert_close(out.float(),expected,rtol=3e-2,atol=1.2e-2)
                torch.testing.assert_close(lse,score.logsumexp(-1),rtol=5e-3,atol=5e-3)
                result.append(dict(op="mla",context=context,heads=heads,rows=rows,splits=split,vector_reduce=vec,median_us=latency(fn)))
                empty_ids=torch.full_like(ids,-1)
                empty,empty_lse=triton_mla_sparse_fwd(q,kv,empty_ids,sm_scale=1/math.sqrt(d),return_lse=True,num_kv_splits=split)
                assert (empty==0).all().item() and torch.isneginf(empty_lse).all().item()
    finally:
        os.environ.pop("KIMI_SM80_MLA_VECTOR_REDUCE",None)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts",type=int,nargs="+",default=[4096,32768,131072])
    p.add_argument("--rows",type=int,nargs="+",default=[1,4,8])
    p.add_argument("--out",default="reports/kernel-sweep.json")
    a=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(8,0)
    assert torch.version.cuda.startswith("13.")
    assert min(a.contexts)>=max(a.rows)+64 and min(a.rows)>0
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32=False
    quant_checks()
    records=[]
    for ctx in a.contexts:
        for rows in a.rows:
            records+=mqa_sweep(ctx,rows)
            for heads in (6,12):
                records+=mla_sweep(heads,rows,ctx)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(status="component_checks_passed",gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,results=records,warning="Synthetic component checks only; no full-model parity."),indent=2))
    print(out)

if __name__=="__main__":
    main()
