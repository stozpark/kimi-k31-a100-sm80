#!/usr/bin/env python3
"""A100 MXFP4 MMA parity, PTX audit, changing-route graph replay and timings.

Run inside the patched image. Hot and rotating-weight-bank CUDA graph timings
are component measurements, not end-to-end throughput claims.
"""
import argparse
import itertools
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import torch

from gpu_sm80_dual_fusion import (
    BF, DEV, close_moe, graph_us, moe_ref, qdq_reference,
)
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig, MoEActivation, apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_fused_mxfp4
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_mma import try_mma_mxfp4
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quant_dequant
from vllm.models.kimi_k3.nvidia.ops.sm80_fusion_plan import fingerprint
from vllm.scalar_type import scalar_types


def parse_config(text):
    values = tuple(int(x) for x in text.split(","))
    if len(values) != 5:
        raise argparse.ArgumentTypeError("expected BN,BK,splitW13,splitW2,warps")
    bn, bk, s1, s2, w = values
    if bn not in (32,64) or bk not in (32,64,128) or s1 not in (1,2,4,8) or s2 not in (1,2,4,8) or w not in (4,8):
        raise argparse.ArgumentTypeError("unsupported MMA config")
    return values


def case(k, n, m, r, e, qdq, mode, patterns, configs, cold_bytes, max_bank_bytes):
    raw1 = torch.randint(0, 256, (e, 2*n, k//2), device=DEV, dtype=torch.uint8)
    raw2 = torch.randint(0, 256, (e, k, n//2), device=DEV, dtype=torch.uint8)
    ex1 = 127 - round(math.log2(math.sqrt(k)*4))
    ex2 = 127 - round(math.log2(math.sqrt(n)*4))
    s1 = torch.randint(ex1-1, ex1+2, (e, 2*n, k//32), device=DEV, dtype=torch.uint8)
    s2 = torch.randint(ex2-1, ex2+2, (e, k, n//32), device=DEV, dtype=torch.uint8)
    w1, w2, p1, p2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=BF), raw1, raw2, s1, s2, None, None)
    weights = (w1, w2, p1, p2)
    x = torch.randn(m, k, device=DEV, dtype=BF)*.25
    if qdq:
        expected = qdq_reference(x)
        x = mxfp8_e4m3_quant_dequant(x)
        torch.testing.assert_close(x, expected, atol=0, rtol=0)
    scores = torch.rand(m, r, device=DEV, dtype=torch.float32)
    scores /= scores.sum(-1, keepdim=True)
    beta, linear = 4., 25.
    act_cfg = ApplyMoEActivationConfig(activation_situ_beta=beta, activation_situ_linear_beta=linear)
    workspace = get_marlin_workspace(x.device)
    emap = None
    if mode == "ep":
        emap = torch.arange(2*e, device=DEV, dtype=torch.int32)
        emap[e:] = -1

    def activation(activation, output, input, **kw):
        apply_moe_activation(activation, output, input, activation_config=act_cfg, **kw)
        if qdq:
            mxfp8_e4m3_quant_dequant(output, out=output)

    def stock(ids, ws=weights):
        a,b,c,d = ws
        return fused_marlin_moe(
            x,a,b,None,None,c,d,scores,ids,scalar_types.float4_e2m1f.id,
            global_num_experts=e if emap is None else 2*e,
            activation=MoEActivation.SITU, activation_func=activation,
            expert_map=emap, workspace=workspace)

    def vector(ids, ws=weights):
        out = torch.empty_like(x)
        assert try_fused_mxfp4(x,*ws,ids,scores,emap,out,beta,linear,qdq,
                              config=(32,64,2)), "vector candidate unsupported"
        return out

    def mma(ids, cfg, ws=weights, audit=None, output=None):
        out = torch.empty_like(x) if output is None else output
        assert try_mma_mxfp4(x,*ws,ids,scores,emap,out,beta,linear,qdq,
                             config=cfg,audit=audit), f"MMA config unsupported {cfg}"
        return out

    def make_ids(pattern, rotation):
        # Valid unique per-token routes for stock comparisons. Shared,
        # shifted and disjoint routing explicitly separate reuse regimes.
        shift = {"shared": 0, "shifted": 3, "disjoint": r}[pattern]
        ids = torch.stack([(torch.arange(r,device=DEV)+i*shift+rotation*r)%e
                           for i in range(m)]).int().contiguous()
        if emap is not None:
            ids[:,1::2] += e
        return ids

    configs = [c for c in configs if k%c[0] == n%c[0] == 0
               and c[2] <= math.ceil(k/c[1]) and c[3] <= math.ceil(n/c[1])]
    if not configs:
        raise RuntimeError(f"no supported MMA configs for K={k}, N={n}")
    per_expert_bytes = sum(t[0].numel()*t.element_size() for t in weights)
    bank_size = per_expert_bytes * e
    # Use real selected experts, not just total allocation size, to check
    # that the working set exceeds A100 L2. Clone only if needed.
    records = []
    for pattern in patterns:
        ids_list = [make_ids(pattern,j) for j in range(max(1,math.ceil(e/r)))]
        ids = ids_list[0]
        actual = ids if emap is None else emap[ids.long()]
        valid_routes = actual[actual >= 0]
        unique_active_experts = len(set(valid_routes.tolist()))
        local = set()
        for a in ids_list:
            vals = a if emap is None else emap[a.long()]
            local.update(int(v) for v in vals.flatten().tolist() if v >= 0)
        if not local:
            raise RuntimeError("empty selected working set")
        selected_bytes = len(local)*per_expert_bytes
        banks = max(1, math.ceil(cold_bytes/selected_bytes))
        if banks*bank_size > max_bank_bytes:
            raise RuntimeError("cold weight bank budget exceeded; adjust test shape or limit")
        wsets = [weights]
        for _ in range(banks-1):
            wsets.append((w1.clone(),w2.clone(),p1.view(torch.uint8).clone().view(p1.dtype),
                          p2.view(torch.uint8).clone().view(p2.dtype)))
        cold = [(i,w) for w in wsets for i in ids_list]
        truth = moe_ref(x,raw1,raw2,s1,s2,ids,scores,emap,beta,linear,qdq)
        base = stock(ids).clone()
        close_moe(base,truth)
        close_moe(vector(ids),truth)
        sh = graph_us([lambda: stock(ids)])
        vh = graph_us([lambda: vector(ids)])
        sc = graph_us([lambda i=i,w=w: stock(i,w) for i,w in cold])
        vc = graph_us([lambda i=i,w=w: vector(i,w) for i,w in cold])
        for cfg in configs:
            audit = {}
            out = mma(ids,cfg,audit=audit)
            if not all(re.search(r"mma\.sync[^;\n]*\.bf16\.bf16", audit.get(name,""))
                       for name in ("w13_ptx","w2_ptx")):
                raise RuntimeError(f"missing BF16 mma.sync PTX: {cfg}")
            errors = [close_moe(out,base),close_moe(out,truth)]
            # Change activation/route IDs on the same captured addresses.
            graph_ids = ids.clone()
            graph_out = torch.empty_like(x)
            orig_x = x.clone()
            try:
                mma(graph_ids,cfg,output=graph_out)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    mma(graph_ids,cfg,output=graph_out)
                replay_cases = [ids_list[-1], make_ids("shared",1)]
                # Force duplicate routes and, with EP, all nonlocal routes.
                replay_cases.append(torch.zeros_like(ids))
                if emap is not None:
                    replay_cases.append(torch.full_like(ids,e))
                for j, changed in enumerate(replay_cases):
                    graph_ids.copy_(changed)
                    x.copy_(orig_x if j%2==0 else -orig_x)
                    graph.replay()
                    ref = moe_ref(x,raw1,raw2,s1,s2,graph_ids,scores,emap,beta,linear,qdq)
                    errors.append(close_moe(graph_out,ref))
                del graph
            finally:
                x.copy_(orig_x)
            errors.append(close_moe(mma(cold[-1][0],cfg,cold[-1][1]),
                                    stock(cold[-1][0],cold[-1][1])))
            mh = graph_us([lambda: mma(ids,cfg)])
            mc = graph_us([lambda i=i,w=w: mma(i,cfg,w) for i,w in cold])
            records.append(dict(k=k,n=n,m=m,topk=r,experts=e,qdq=qdq,mode=mode,
                                routing=pattern,config=cfg,mma_ptx=True,
                                unique_active_experts=unique_active_experts,
                                valid_routes=valid_routes.numel(),
                                max_relative_error=max(errors),
                                stock_hot_us=sh,vector_hot_us=vh,mma_hot_us=mh,
                                stock_cold_us=sc,vector_cold_us=vc,mma_cold_us=mc,
                                speedup_vs_best=min(min(sh,vh)/mh,min(sc,vc)/mc),
                                cold_selected_bytes=banks*selected_bytes))
        del cold,wsets
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--shapes",nargs="+",default=["512x256","2048x256"])
    p.add_argument("--rows",nargs="+",type=int,default=[1,4,5,6,8])
    p.add_argument("--experts",type=int,default=64)
    p.add_argument("--topk",type=int,default=16)
    p.add_argument("--mode",choices=["tp","ep","both"],default="both")
    p.add_argument("--routing",nargs="+",choices=["shared","shifted","disjoint"],
                   default=["shared","shifted","disjoint"])
    p.add_argument("--config",action="append",type=parse_config)
    p.add_argument("--cold-mib",type=int,default=96)
    p.add_argument("--max-bank-gib",type=float,default=8.)
    p.add_argument("--out",type=Path,default=Path("reports/mma-moe.json"))
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new run label")
    if torch.cuda.get_device_capability()!=(8,0) or not (torch.version.cuda or "").startswith("13."):
        raise RuntimeError("require SM80 and CUDA13")
    if not 1<=a.topk<=min(32,a.experts) or any(not 1<=m<=8 for m in a.rows):
        p.error("invalid test rows/topk")
    if a.cold_mib<96 or a.max_bank_gib<=0:
        p.error("require at least 96 MiB selected cold weights and positive bank budget")
    shapes = [tuple(map(int,s.lower().split("x"))) for s in a.shapes]
    if any(not (64<=k<=8192 and 64<=n<=4096 and k%64==n%64==0) for k,n in shapes):
        p.error("shapes must satisfy the MMA and Marlin packed layout")
    configs = a.config or [(32,64,1,1,4),(32,64,2,2,4),(64,64,2,1,4),
                           (32,32,4,2,4),(32,128,2,1,4),(32,64,2,2,8)]
    torch.manual_seed(2718)
    torch.backends.cuda.matmul.allow_tf32=False
    modes = ["tp","ep"] if a.mode=="both" else [a.mode]
    if a.quick:
        shapes, a.rows, configs, a.routing = shapes[:1], [1,5], configs[:1], ["shared","shifted"]
    records = []
    for (k,n),m,qdq,mode in itertools.product(shapes,a.rows,[False,True],modes):
        records += case(k,n,m,a.topk,a.experts,qdq,mode,a.routing,configs,
                        a.cold_mib*2**20,int(a.max_bank_gib*2**30))
        print(f"PASS {k}x{n} M={m} QDQ={qdq} {mode}",flush=True)
    result = dict(schema=1,status="mma_component_checks_passed",runtime=fingerprint(),
                  gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                  torch=torch.__version__,coverage=dict(shapes=shapes, rows=a.rows,
                      qdq=[False,True],modes=modes,routing=a.routing,configs=configs,
                      experts=a.experts,topk=a.topk),results=records,
                  warning="Synthetic component timing, not full-model or production qualification.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(a.out)


if __name__=="__main__":
    with torch.inference_mode():
        main()
