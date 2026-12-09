#!/usr/bin/env python3
"""Strict same-output QDQ/align qualification and graph microbench on SM80.

Run inside the patched image. A component winner is not a serving winner.
Compare only qualified configurations; no approximate-parity promotion.
"""
import argparse
import itertools
import json
import math
import os
from types import SimpleNamespace
from pathlib import Path
import statistics

import torch

from vllm.model_executor.layers.fused_moe.experts.sm80_marlin_align import try_align
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_marlin_situ_qdq
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
from vllm.model_executor.layers.quantization.utils.sm80_qdq import (
    INPUT_CONFIGS, EPILOGUE_CONFIGS, round_e4m3_to_f32,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.common import e4m3_uint8_to_f32, f32_to_e4m3_uint8


@triton.jit
def codec_pair(X, A, B, N: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(X + i, i < N, other=0.)
    tl.store(A + i, e4m3_uint8_to_f32(f32_to_e4m3_uint8(x)), i < N)
    tl.store(B + i, round_e4m3_to_f32(x), i < N)


def same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check_codec():
    bf16_bits = (torch.arange(65536, device="cuda", dtype=torch.int32) << 16)
    random_bits = torch.randint(-(2**31), 2**31-1, (131072,), device="cuda", dtype=torch.int32)
    # All E4M3 midpoints and adjacent FP32 values.
    grid = [m/512. for m in range(8)] + [
        math.ldexp(1.+m/8., e-7) for e in range(1,16) for m in range(8)
        if (e,m)!=(15,7)]
    mid = torch.tensor([(a+b)/2 for a,b in zip(grid,grid[1:])],
                       dtype=torch.float32,device="cuda").view(torch.int32)
    near = torch.cat([mid-1,mid,mid+1])
    x = torch.cat([bf16_bits, random_bits, near, near | (-2**31)]).view(torch.float32)
    a,b = torch.empty_like(x),torch.empty_like(x)
    codec_pair[(triton.cdiv(x.numel(),256),)](x,a,b,x.numel(),256,num_warps=4)
    if not same_bits(a,b):
        raise RuntimeError("direct codec fails bitwise GPU comparison")


def graph_us(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/160)
    return statistics.median(samples)


def sample(rows, cols):
    x = torch.randn(rows,cols//32,32,device="cuda")
    scale = torch.exp2(torch.randint(-30,31,(rows,cols//32,1),device="cuda").float())
    x = (x*scale).to(torch.bfloat16).view(rows,cols)
    x[:,0] = -0.
    x[:,1] = 0.
    x[:,2] = 2.**-126
    x[:,3] = -2.**-126
    if cols>=64:
        x[:,32:64] = 0.
    return x


def qdq_case(kind, rows, cols, configs):
    x = sample(rows, cols if kind=="input" else 2*cols)
    y_ref = torch.empty((rows,cols),dtype=torch.bfloat16,device="cuda")
    y = torch.empty_like(y_ref)
    if kind=="input":
        def baseline():
            mxfp8_e4m3_quant_dequant(x,out=y_ref)
        def candidate(config):
            mxfp8_e4m3_quant_dequant(x,out=y,sm80_config=config)
    else:
        def baseline():
            assert try_marlin_situ_qdq(x,y_ref,4.,25.,config=(128,4,False))
        def candidate(config):
            assert try_marlin_situ_qdq(x,y,4.,25.,config=config)
    baseline()
    stock_us = graph_us(baseline)
    original = x.clone()
    alternate = sample(*x.shape)
    records = []
    for config in configs:
        x.copy_(original)
        baseline()
        candidate(config)
        valid = same_bits(y,y_ref)
        if valid and kind=="input":
            alias = x.clone()
            mxfp8_e4m3_quant_dequant(alias,out=alias,sm80_config=config)
            valid = same_bits(alias,y_ref)
        if valid:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                candidate(config)
            x.copy_(alternate)
            graph.replay()
            baseline()
            valid = same_bits(y,y_ref)
            del graph
        x.copy_(original)
        elapsed = graph_us(lambda: candidate(config)) if valid else None
        record = dict(kind=kind,rows=rows,cols=cols,config=config,
                      bitwise=valid,stock_us=stock_us,candidate_us=elapsed,
                      speedup=stock_us/elapsed if elapsed else None)
        records.append(record)
        print(json.dumps(record),flush=True)
    return records


def normalized_layout(tensors, c, block):
    ids, experts, total = [t.cpu() for t in tensors]
    n = int(total.item())
    assert n % block == 0 and 0<=n<=c*block
    groups = {}
    for pos in range(n//block):
        e = int(experts[pos])
        assert e>=0
        groups.setdefault(e,[]).extend(i for i in ids[pos*block:(pos+1)*block].tolist() if i<c)
    assert all(int(i)==c for i in ids[n:].tolist())
    assert all(int(i)==-1 for i in experts[n//block:].tolist())
    return {e:sorted(g) for e,g in groups.items()},n


def align_cases():
    rows = []
    for m in (1,2,3,4,5,6,7,8):
        ids = torch.empty(m,16,dtype=torch.int32,device="cuda")
        def stock():
            return moe_align_block_size(ids,8,896,None,ignore_invalid_experts=True)
        def candidate():
            out = try_align(ids,8,896,None)
            assert out is not None
            return out
        for pattern in ("random","shared","one_expert","padding"):
            if pattern=="random":
                ids.copy_(torch.stack([torch.randperm(896,device="cuda")[:16] for _ in range(m)]))
            elif pattern=="shared":
                ids.copy_(torch.arange(16,device="cuda").expand(m,16))
            elif pattern=="one_expert":
                ids.fill_(17)
            else:
                ids.fill_(-1)
            expected = {}
            for i,e in enumerate(ids.flatten().tolist()):
                if 0<=e<896:
                    expected.setdefault(e,[]).append(i)
            expected_total = sum((len(r)+7)//8*8 for r in expected.values())
            z = candidate()
            assert normalized_layout(z,ids.numel(),8)==(expected,expected_total)
            # Only compare valid IDs against stock; the independent oracle
            # covers the invalid padding sentinel without relying on stock.
            if pattern!="padding":
                assert normalized_layout(stock(),ids.numel(),8)==(expected,expected_total)
        ids.copy_(torch.stack([torch.randperm(896,device="cuda")[:16] for _ in range(m)]))
        old,new = graph_us(stock),graph_us(candidate)
        rows.append(dict(kind="align",rows=m,cols=896,config=[8],bitwise=True,
                         stock_us=old,candidate_us=new,speedup=old/new))
        # Actual capture replay with changing route IDs.
        candidate()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = candidate()
        ids.copy_(torch.arange(16,device="cuda").expand(m,16))
        g.replay()
        assert normalized_layout(captured,ids.numel(),8)==normalized_layout(stock(),ids.numel(),8)
        del g
        print(json.dumps(rows[-1]),flush=True)
    return rows


def check_marlin_alignment():
    # Compare complete W13 -> SiTU/QDQ -> W2 -> route reduction, not just
    # sorted metadata. Real model shapes/weights must still be qualified.
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
    from vllm.scalar_type import scalar_types

    e,k,n,r = 160,512,256,16
    w1 = torch.randint(0,256,(e,2*n,k//2),device="cuda",dtype=torch.uint8)
    w2 = torch.randint(0,256,(e,k,n//2),device="cuda",dtype=torch.uint8)
    s1 = torch.full((e,2*n,k//32),120,device="cuda",dtype=torch.uint8)
    s2 = torch.full((e,k,n//32),120,device="cuda",dtype=torch.uint8)
    p1,p2,q1,q2,_,_ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=torch.bfloat16),w1,w2,s1,s2,None,None)
    workspace = get_marlin_workspace(torch.device("cuda"))
    def activation(act,output,input,**kw):
        assert act == MoEActivation.SITU
        assert try_marlin_situ_qdq(input,output,4.,25.,config=(128,4,False))
    prior = os.environ.get("KIMI_SM80_MARLIN_ALIGN")
    try:
        for m in (1,5,8):
            x = mxfp8_e4m3_quant_dequant(torch.randn(m,k,device="cuda",dtype=torch.bfloat16)*.25)
            weights = torch.rand(m,r,device="cuda")
            weights /= weights.sum(-1,keepdim=True)
            ids = torch.stack([torch.randperm(e,device="cuda")[:r] for _ in range(m)]).int()
            for shared in (False,True):
                if shared:
                    ids.copy_(torch.arange(r,device="cuda").expand(m,r))
                def run(enabled):
                    os.environ["KIMI_SM80_MARLIN_ALIGN"] = str(int(enabled))
                    return fused_marlin_moe(
                        x,p1,p2,None,None,q1,q2,weights,ids,
                        scalar_types.float4_e2m1f.id,
                        global_num_experts=e,activation=MoEActivation.SITU,
                        activation_func=activation,workspace=workspace)
                baseline=run(False).clone()
                candidate=run(True)
                assert torch.isfinite(baseline).all()
                if not same_bits(candidate,baseline):
                    raise RuntimeError("full Marlin alignment output mismatch")
    finally:
        if prior is None:
            os.environ.pop("KIMI_SM80_MARLIN_ALIGN",None)
        else:
            os.environ["KIMI_SM80_MARLIN_ALIGN"]=prior
    print("MARLIN_ALIGNMENT_OUTPUT_BITWISE_PASS",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--input-widths",nargs="+",type=int,default=[512,1536,2048])
    p.add_argument("--epilogue-widths",nargs="+",type=int,default=[256,512])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("output already exists")
    if any(x<=0 or x%32 for x in a.input_widths+a.epilogue_widths):
        p.error("widths must be positive multiples of 32")
    if torch.cuda.get_device_capability()!=(8,0) or not (torch.version.cuda or "").startswith("13."):
        raise RuntimeError("require A100 SM80 CUDA13")
    torch.manual_seed(2027)
    check_codec()
    print("DIRECT_CODEC_BITWISE_PASS",flush=True)
    in_cfg=INPUT_CONFIGS if not a.quick else ((4,512,2),(1,128,1),(1,256,1))
    ep_cfg=EPILOGUE_CONFIGS if not a.quick else ((128,4),(128,1),(128,2))
    rows_i=(1,2,3,4,5,6,7,8) if not a.quick else (1,5,8)
    rows_e=(16,32,48,64,80,96,112,128,256) if not a.quick else (16,80,128)
    records=[]
    for kind,rs,ws,cfgs in (("input",rows_i,a.input_widths,in_cfg),
                            ("epilogue",rows_e,a.epilogue_widths,ep_cfg)):
        configs=[(*cfg,dr) for cfg in cfgs for dr in (False,True)]
        for r,w in itertools.product(rs,ws):
            records.extend(qdq_case(kind,r,w,configs))
    records.extend(align_cases())
    check_marlin_alignment()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status="component_sweep_complete",gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,torch=torch.__version__,quick=a.quick,
                codec_bitwise=True,results=records,
                warning="Graph component timing only; no full-model or original-hardware quality claim.")
    with a.out.open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    with torch.inference_mode():
        main()
