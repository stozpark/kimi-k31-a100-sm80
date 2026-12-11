#!/usr/bin/env python3
"""SM80 single-launch preparation: bitwise reference and whole Marlin gate."""
import argparse
import os
from types import SimpleNamespace

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.experts.sm80_marlin_align import try_align
from vllm.model_executor.layers.fused_moe.experts.sm80_marlin_prep import try_prepare
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_marlin_situ_qdq
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
from vllm.scalar_type import scalar_types
from gpu_sm80_marlin_qdq import same_bits, graph_us

DEV, BF = "cuda", torch.bfloat16


def baseline(x, ids, e):
    aligned = try_align(ids,8,e,None)
    assert aligned is not None
    return mxfp8_e4m3_quant_dequant(x), aligned


def candidate(x, ids, e):
    result = try_prepare(x,ids,e,e,None)
    assert result is not None, "unexpected fallback"
    return result


def check(a,b):
    assert same_bits(a[0],b[0]), "QDQ changed"
    for lhs,rhs in zip(a[1],b[1]):
        assert torch.equal(lhs,rhs), "route metadata changed"


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph,result


def patterns(ids,e):
    m,r = ids.shape
    yield torch.stack([torch.randperm(e,device=DEV)[:r] for _ in range(m)]).to(ids.dtype)
    yield torch.arange(r,device=DEV,dtype=ids.dtype).expand(m,r)
    yield torch.full_like(ids,e-1)
    yield torch.full_like(ids,-1)
    a = torch.arange(m*r,device=DEV,dtype=ids.dtype).reshape(m,r) % e
    a.reshape(-1)[::3] = -1
    a.reshape(-1)[1::4] = e
    yield a


def primitive(m,k,e=896,dtype=torch.int32):
    x = torch.randn(m,k,device=DEV,dtype=BF)
    ids = torch.zeros(m,16,device=DEV,dtype=dtype)
    original = x.clone()
    old = lambda: baseline(x,ids,e)
    new = lambda: candidate(x,ids,e)
    g0,a = capture(old)
    g1,b = capture(new)
    for i,route in enumerate(patterns(ids,e)):
        ids.copy_(route)
        x.copy_(original * (2.**(i-2)))
        g0.replay();g1.replay()
        check(a,b)
        check(old(),new())
    # Include every BF16 bit pattern, in blocks containing comparable
    # magnitudes; compare raw output bits, including signed zero and NaN.
    if m*k == 65536:
        x.copy_(torch.arange(65536,device=DEV,dtype=torch.int32)
                .to(torch.int16).view(BF).reshape_as(x))
        check(old(),new())
        g0.replay();g1.replay()
        check(a,b)
    x.copy_(original)
    ids.copy_(next(patterns(ids,e)))
    check(old(),new())
    t0,t1 = graph_us(old),graph_us(new)
    print(dict(check="primitive",m=m,k=k,ids_dtype=str(dtype),
               separate_us=t0,fused_us=t1,speedup=t0/t1),flush=True)


def full(k,n,e,m):
    r = 16
    raw1 = torch.randint(0,256,(e,2*n,k//2),device=DEV,dtype=torch.uint8)
    raw2 = torch.randint(0,256,(e,k,n//2),device=DEV,dtype=torch.uint8)
    s1 = torch.full((e,2*n,k//32),120,device=DEV,dtype=torch.uint8)
    s2 = torch.full((e,k,n//32),120,device=DEV,dtype=torch.uint8)
    w1,w2,q1,q2,_,_ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=BF),raw1,raw2,s1,s2,None,None)
    ws = get_marlin_workspace(torch.device(DEV))
    x = torch.randn(m,k,device=DEV,dtype=BF)*.25
    ids = torch.stack([torch.randperm(e,device=DEV)[:r] for _ in range(m)]).int()
    weights = torch.rand(m,r,device=DEV)
    weights /= weights.sum(-1,keepdim=True)
    def activation(act,out,inp,**kw):
        assert act == MoEActivation.SITU
        assert try_marlin_situ_qdq(inp,out,4.,25.,config=(128,4,False))
    def reduce(inp,out,topk_ids,expert_map):
        ops.moe_sum(inp,out)
        return out
    def run(fused):
        if fused:
            q,aligned = candidate(x,ids,e)
        else:
            q,aligned = mxfp8_e4m3_quant_dequant(x),None
        return fused_marlin_moe(q,w1,w2,None,None,q1,q2,weights,ids,
            scalar_types.float4_e2m1f.id,global_num_experts=e,
            activation=MoEActivation.SITU,activation_func=activation,
            moe_sum=reduce,workspace=ws,prealigned=aligned)
    def check_full(a,b):
        assert a is not None and b is not None
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert same_bits(a,b), "whole Marlin output changed"
    check_full(run(False),run(True))
    g0,a = capture(lambda:run(False))
    g1,b = capture(lambda:run(True))
    for i in range(6):
        x.copy_(torch.randn_like(x)*.25)
        if i%2:
            ids.copy_(torch.arange(r,device=DEV).expand(m,r))
        else:
            ids.copy_(torch.stack([torch.randperm(e,device=DEV)[:r] for _ in range(m)]))
        weights.copy_(torch.rand_like(weights))
        weights.div_(weights.sum(-1,keepdim=True))
        g0.replay();g1.replay()
        check_full(a,b)
    # Includes both GEMMs, same SiTU/QDQ and native route reduction.
    t0,t1 = graph_us(lambda:run(False)),graph_us(lambda:run(True))
    print(dict(check="full_marlin",m=m,k=k,n=n,e=e,
               separate_us=t0,fused_us=t1,speedup=t0/t1),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes",nargs="+",default=["512x256","1536x256"])
    p.add_argument("--rows",type=int,nargs="+",default=[1,5,8])
    p.add_argument("--experts",type=int,default=160)
    a = p.parse_args()
    assert torch.cuda.get_device_capability() == (8,0)
    assert a.experts > 128 and a.experts <= 65536
    os.environ["KIMI_SM80_MARLIN_ALIGN"] = "1"
    os.environ["KIMI_SM80_QDQ_INPUT"] = "stock"
    os.environ["KIMI_SM80_QDQ_ROUND"] = "stock"
    torch.manual_seed(2027)
    with torch.inference_mode():
        for m in range(1,9):
            for k in (32,512,544,1536,2048):
                primitive(m,k,dtype=torch.int32 if m%2 else torch.int64)
        primitive(8,8192)
        for shape in a.shapes:
            k,n = map(int,shape.split("x"))
            for m in a.rows:
                full(k,n,a.experts,m)
    print(dict(component_gate="PASS_FUSED_MARLIN_PREP_BITWISE",
               deployment_gate="PENDING_REAL_MODEL"),flush=True)


if __name__ == "__main__":
    main()
