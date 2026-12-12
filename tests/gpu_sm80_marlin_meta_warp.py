#!/usr/bin/env python3
"""Strict real Marlin W13/W2 gate; same image, zero numerical tolerance."""
import argparse
import os
from types import SimpleNamespace

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_marlin_situ_qdq
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
from vllm.scalar_type import scalar_types
from gpu_sm80_marlin_prep import capture
from gpu_sm80_marlin_qdq import same_bits, graph_us

BF = torch.bfloat16
MODES = {"meta-warp": "KIMI_SM80_MARLIN_META_WARP",
         "scale-reuse": "KIMI_SM80_MARLIN_SCALE_REUSE",
         "tail-load": "KIMI_SM80_MARLIN_TAIL_LOAD",
         "a-row-base": "KIMI_SM80_MARLIN_A_ROW_BASE",
         "fp4-codec": "KIMI_SM80_MARLIN_FP4_CODEC",
         "direct-reduce": "KIMI_SM80_MARLIN_DIRECT_REDUCE",
         "router-reg": "KIMI_SM80_MARLIN_ROUTER_REG"}


def case(k, n, e, m, candidate):
    env_key = MODES[candidate]
    r = 16
    raw1 = torch.randint(0, 256, (e, 2*n, k//2), device="cuda", dtype=torch.uint8)
    raw2 = torch.randint(0, 256, (e, k, n//2), device="cuda", dtype=torch.uint8)
    s1 = torch.randint(118, 123, (e, 2*n, k//32), device="cuda", dtype=torch.uint8)
    s2 = torch.randint(118, 123, (e, k, n//32), device="cuda", dtype=torch.uint8)
    w1, w2, q1, q2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=BF), raw1, raw2, s1, s2, None, None)
    del raw1, raw2, s1, s2
    x = torch.randn(m, k, device="cuda", dtype=BF)*.25
    ids = torch.arange(r, device="cuda", dtype=torch.int32).expand(m, r).clone()
    weights = torch.rand(m, r, device="cuda")
    weights /= weights.sum(-1, keepdim=True)
    ws = get_marlin_workspace(x.device)

    def run(mode, snapshot=False):
        os.environ[env_key] = mode
        parts = []
        def activation(act, out, inp, **kw):
            assert act == MoEActivation.SITU
            if snapshot:
                parts.append(inp.clone())
            assert try_marlin_situ_qdq(inp, out, 4., 25., config=(128,4,False))
            if snapshot:
                parts.append(out.clone())
        def reduce(inp, out, topk_ids, expert_map):
            if snapshot:
                parts.append(inp.clone())
            ops.moe_sum(inp, out)
            return out
        y = fused_marlin_moe(
            mxfp8_e4m3_quant_dequant(x), w1, w2, None, None, q1, q2,
            weights, ids, scalar_types.float4_e2m1f.id,
            global_num_experts=e, activation=MoEActivation.SITU,
            activation_func=activation, moe_sum=reduce, workspace=ws)
        if snapshot:
            return (*parts, y)
        return y

    def check(a, b):
        assert len(a) == len(b) == 4
        for name, lhs, rhs in zip(("W13", "SiTU-QDQ", "W2", "MoE"), a, b):
            assert torch.isfinite(lhs).all() and torch.isfinite(rhs).all(), name
            assert same_bits(lhs, rhs), f"{name} differs"

    # Separate graphs; host mode is resolved at capture, not replay.
    # 'require' throws on any stock fallback in these test shapes.
    check(run("off", True), run("require", True))
    g0, a = capture(lambda: run("off", True))
    g1, b = capture(lambda: run("require", True))
    for pattern in range(8):
        x.copy_(torch.randn_like(x)*.25)
        if pattern % 3 == 0:
            ids.copy_(torch.arange(r, device="cuda").expand(m, r))
        elif pattern % 3 == 1:
            ids.copy_(torch.stack([torch.randperm(e, device="cuda")[:r] for _ in range(m)]))
        else:
            ids.copy_((torch.arange(m*r, device="cuda").reshape(m,r)+pattern) % e)
        weights.copy_(torch.rand_like(weights))
        weights.div_(weights.sum(-1,keepdim=True))
        g0.replay()
        g1.replay()
        check(a,b)
        check(run("off",True),run("require",True))
        assert torch.count_nonzero(ws).item() == 0, "Split-K locks not reset"
    del g0, g1, a, b
    t0 = graph_us(lambda:run("off"))
    t1 = graph_us(lambda:run("require"))
    print(dict(k=k,n=n,e=e,m=m,candidate=candidate,bitwise=True,
               stock_us=t0,candidate_us=t1,speedup=t0/t1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", choices=tuple(MODES), default="meta-warp")
    p.add_argument("--shapes",nargs="+",default=["512x256","1536x256"])
    p.add_argument("--rows",nargs="+",type=int,default=[1,5,8])
    p.add_argument("--experts",type=int,default=160)
    args=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert args.experts>128 and all(1<=m<=8 for m in args.rows)
    for key in MODES.values():
        os.environ[key]="off"
    os.environ["KIMI_SM80_MARLIN_TRACE"]="0"
    os.environ["KIMI_SM80_MARLIN_ALIGN"]="0"
    os.environ["KIMI_SM80_MARLIN_FUSED_PREP"]="0"
    os.environ["KIMI_SM80_QDQ_INPUT"]="stock"
    os.environ["KIMI_SM80_QDQ_ROUND"]="stock"
    torch.manual_seed(2028)
    try:
        with torch.inference_mode():
            for shape in args.shapes:
                k,n=map(int,shape.split("x"))
                assert k>0 and n>0 and k%128==n%128==0
                for m in args.rows:
                    case(k,n,args.experts,m,args.candidate)
    finally:
        for key in MODES.values():
            os.environ[key]="off"
    print(f"PASS_{args.candidate.upper().replace('-', '_')}_W13_W2_BITS; "
          "full-model qualification pending",flush=True)


if __name__=="__main__":
    main()
