#!/usr/bin/env python3
"""Real routed Marlin GEMM gate with provable Split-K and router coverage."""
import argparse
import os
from types import SimpleNamespace

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
from vllm.scalar_type import scalar_types
from gpu_sm80_marlin_meta_warp import MODES
from gpu_sm80_marlin_prep import capture
from gpu_sm80_marlin_qdq import same_bits

BF = torch.bfloat16
GEOMETRIES = ((128,128),(64,128),(128,64))


def case(candidate, tk, tn, m, mul):
    # One M8 route block, two/four N tiles, eight/sixteen K tiles.
    # With a full A100 grid (blocks_per_sm=1), DP part is empty and
    # iters=ceil(n_tiles*k_tiles/grid)=1. Each column has k_tiles
    # participants: the real stock FP32 cross-CTA path must execute.
    k,n,e = 1024,128,2
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    kt,nt = k//tk, (2*n)//tn
    assert 1 < kt and kt*nt <= sms
    env = MODES[candidate]
    raw1 = torch.randint(0,256,(e,2*n,k//2),device="cuda",dtype=torch.uint8)
    raw2 = torch.randint(0,256,(e,k,n//2),device="cuda",dtype=torch.uint8)
    s1 = torch.randint(118,123,(e,2*n,k//32),device="cuda",dtype=torch.uint8)
    s2 = torch.randint(118,123,(e,k,n//32),device="cuda",dtype=torch.uint8)
    w1,_,q1,_,_,_ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=BF),raw1,raw2,s1,s2,None,None)
    a = torch.randn(m,k,device="cuda",dtype=BF)*.25
    ids = torch.full((8,),m,device="cuda",dtype=torch.int32)
    ids[:m] = torch.arange(m,device="cuda",dtype=torch.int32)
    experts = torch.zeros(1,device="cuda",dtype=torch.int32)
    padded = torch.tensor([8],device="cuda",dtype=torch.int32)
    weights = torch.rand(m,1,device="cuda",dtype=torch.float32)
    ws = get_marlin_workspace(a.device)

    def run(mode):
        os.environ[env] = mode
        return ops.moe_wna16_marlin_gemm(
            a,None,w1,None,q1,None,None,ws,ids,experts,padded,weights,
            moe_block_size=8,top_k=1,mul_topk_weights=mul,
            b_q_type=scalar_types.float4_e2m1f,size_m=m,size_n=2*n,size_k=k,
            use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False,
            thread_k=tk,thread_n=tn,blocks_per_sm=1)

    def check(x,y):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        assert same_bits(x,y), (candidate,tk,tn,m,mul)
        assert not torch.count_nonzero(ws).item(), "Split-K locks not reset"

    check(run("off"),run("require"))
    g0,x = capture(lambda:run("off"))
    g1,y = capture(lambda:run("require"))
    for i in range(8):
        a.copy_(torch.randn_like(a)*.25)
        experts.fill_(i % e)
        weights.copy_(torch.rand_like(weights))
        if i == 0:
            weights.fill_(0.)
        elif i == 1:
            weights.fill_(-0.)
        elif i == 2:
            weights.fill_(1.)
        g0.replay()
        g1.replay()
        check(x,y)
        check(run("off"),run("require"))
    print(dict(gate="PASS_FORCED_SPLIT_K_BITS",candidate=candidate,
               tk=tk,tn=tn,m=m,router=mul,slice_count=kt,grid=sms),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",choices=["direct-reduce","router-reg"],required=True)
    args=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert torch.cuda.get_device_properties(0).multi_processor_count>=32
    for key in MODES.values():
        os.environ[key]="off"
    torch.manual_seed(20261212)
    try:
        with torch.inference_mode():
            for tk,tn in GEOMETRIES:
                for m in (1,5,8):
                    for mul in (False,True):
                        case(args.candidate,tk,tn,m,mul)
    finally:
        for key in MODES.values():
            os.environ[key]="off"
    print("PASS_FORCED_SPLIT_K_AND_ROUTER; full-model qualification pending",flush=True)


if __name__=="__main__":
    main()
