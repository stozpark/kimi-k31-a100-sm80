#!/usr/bin/env python3
"""Native W13 epilogue: strict W13, activation and W2 output parity."""
import argparse
from types import SimpleNamespace
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_marlin_situ_qdq
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
from vllm.scalar_type import scalar_types
from gpu_sm80_marlin_qdq import same_bits, graph_us


def case(k,n,e):
    r=16
    bf=torch.bfloat16
    raw1=torch.randint(0,256,(e,2*n,k//2),dtype=torch.uint8,device="cuda")
    raw2=torch.randint(0,256,(e,k,n//2),dtype=torch.uint8,device="cuda")
    s1=torch.randint(119,124,(e,2*n,k//32),dtype=torch.uint8,device="cuda")
    s2=torch.randint(119,124,(e,k,n//32),dtype=torch.uint8,device="cuda")
    w1,w2,q1,q2,_,_=prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=bf),raw1,raw2,s1,s2,None,None)
    ws=get_marlin_workspace(torch.device("cuda"))
    qtype=scalar_types.float4_e2m1f
    for m in (1,2,4,5,8):
        x=mxfp8_e4m3_quant_dequant(torch.randn(m,k,device="cuda",dtype=bf)*.25)
        ids=torch.stack([torch.randperm(e,device="cuda")[:r] for _ in range(m)]).int()
        weights=torch.rand(m,r,device="cuda")
        weights/=weights.sum(-1,keepdim=True)
        a=torch.empty(m*r,2*n,device="cuda",dtype=bf)
        b=torch.empty_like(a)
        ya=torch.empty(m*r,n,device="cuda",dtype=bf)
        yb=torch.empty_like(ya)
        def args(out):
            si,ei,npad=moe_align_block_size(ids,8,e,None,ignore_invalid_experts=True)
            return (x,out,w1,None,q1,None,None,ws,si,ei,npad,weights,
                    8,r,False,qtype.id,m,2*n,k,False,True,False,-1,-1,-1)
        def old():
            torch.ops._moe_C.moe_wna16_marlin_gemm(*args(a))
            assert try_marlin_situ_qdq(a,ya,4.,25.,config=(128,4,False))
        def new():
            torch.ops._moe_C.moe_wna16_marlin_gemm_situ_qdq(*args(b),yb,4.,25.)
        def parity():
            old()
            yb.fill_(float("nan"))
            new()
            assert torch.isfinite(yb).all()
            assert same_bits(a,b),"W13 changed"
            assert same_bits(ya,yb),"native SiTU-QDQ differs from measured fused path"
        parity()
        # Force shared and disjoint routes and changing graph addresses' values.
        ids.copy_(torch.arange(r,device="cuda").expand(m,r))
        parity()
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            new()
        for _ in range(3):
            x.copy_(mxfp8_e4m3_quant_dequant(torch.randn_like(x)*.25))
            ids.copy_(torch.stack([torch.randperm(e,device="cuda")[:r] for _ in range(m)]))
            yb.fill_(float("nan"))
            g.replay()
            old()
            assert same_bits(a,b) and same_bits(ya,yb),"graph replay mismatch"
        del g
        def activation(act,output,input,**kw):
            assert try_marlin_situ_qdq(input,output,4.,25.,config=(128,4,False))
        def full(native):
            return fused_marlin_moe(x,w1,w2,None,None,q1,q2,weights,ids,qtype.id,
                global_num_experts=e,activation=MoEActivation.SITU,activation_func=activation,
                workspace=ws,native_situ_qdq=(4.,25.) if native else None)
        assert same_bits(full(False),full(True)),"full Marlin output mismatch"
        print(dict(m=m,k=k,n=n,stock_us=graph_us(old),native_us=graph_us(new)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes",nargs="+",default=["512x256","1536x256"])
    p.add_argument("--experts",type=int,default=160)
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert (torch.version.cuda or "").startswith("13.")
    assert a.experts>128
    torch.manual_seed(2027)
    with torch.inference_mode():
        for shape in a.shapes:
            k,n=map(int,shape.split("x"))
            assert k%128==0 and n%256==0
            case(k,n,a.experts)
    print("NATIVE_SITU_BITWISE_PASS")
