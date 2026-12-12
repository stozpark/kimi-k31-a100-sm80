"""TP8 synthetic prefill qualification on A100; no model checkpoint needed."""
import argparse
import time

import torch
import torch.distributed as dist

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment, initialize_model_parallel, get_tp_group,
    destroy_model_parallel, destroy_distributed_environment,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_prefill_shard import run_window, certify, long_context_shape
from vllm.v1.attention.ops.sm80_prefill_local_pair import run_local_pair, eligible_shape
from vllm.v1.attention.ops.sm80_indexer_audit import row_selection, unique_sets_equal
from vllm.v1.worker.workspace import init_workspace_manager


def check_certificate(device):
    k, w = 2048, 4096
    s = torch.arange(w, dtype=torch.float32, device=device).repeat(5, 1)
    ends = torch.tensor([0, 17, w, w, w], dtype=torch.int32, device=device)
    ids = torch.full((5,k), -1, dtype=torch.int32, device=device)
    ids[1,:17] = torch.arange(17, dtype=torch.int32, device=device)
    ids[2:] = torch.arange(w-k,w,dtype=torch.int32,device=device)
    s[3].zero_()
    s[4,0] = float("nan")
    expected = torch.tensor([False, False, False, True, True], device=device)
    assert torch.equal(certify(s,ends,ids),expected)
    ids[2,0] = ids[2,1]
    expected[2] = True
    assert torch.equal(certify(s,ends,ids),expected)


def run(tp, rows, width, repeats, shadow, ties=False, *, selective=False, direct=False, reuse=False,
        score_block=0, fused_score=False, long_context_only=False, dynamic_certificate=False,
        compact_certificate=False,
        local_pair=False, zero_start=False):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(2027)
    q = torch.randn(rows,32,128,device=device).to(torch.float8_e4m3fn)
    key = torch.randn(width+64,128,device=device).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-4,1,(width+64,),device=device).float())
    weights = torch.rand(rows,32,device=device)
    ks = torch.full((rows,),0 if zero_start else 64,device=device,dtype=torch.int32)
    ends = (width-torch.arange(rows-1,-1,-1,device=device,dtype=torch.int32)).clamp_min(1)
    ke = ks+ends
    if ties:
        weights[0].zero_()
    k = 2048
    out = torch.full((rows,k),-1,device=device,dtype=torch.int32)
    topk = get_indexer_topk("auto")

    def stock(dest=None):
        relative_ends = (ke-ks).contiguous()
        full = score(q,(key,scales),weights,ks,ke,width)
        ids = torch.full_like(out,-1) if dest is None else dest
        topk.forward_prefill(full,None,relative_ends,ids,k)
        return full,ids

    expected_dispatch = (eligible_shape(rows,width) if local_pair else
                         not long_context_only or long_context_shape(rows,width))

    def candidate(mode):
        if local_pair:
            handled = run_local_pair("shadow" if mode.startswith("shadow") else "active",
                                     q,(key,scales),weights,ks,ke,width,out,"auto",tp,
                                     zero_start=zero_start)
        else:
            handled = run_window(mode,q,(key,scales),weights,ks,ke,width,out,"auto",tp,
                                 direct_bf16=direct,key_reuse=reuse,score_block=score_block,
                                 fused_score=fused_score,long_context_only=long_context_only,
                                 dynamic_certificate=dynamic_certificate,
                                 compact_certificate=compact_certificate)
        assert handled == expected_dispatch, "shape-policy dispatch mismatch"
        if not handled:
            stock(out)

    def gate(ok, label):
        status = torch.tensor(int(ok), device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if not bool(status):
            raise AssertionError(label + "; DO NOT DEPLOY")

    full,ids = stock()
    lengths = ends.tolist()
    valid, boundary_ties = row_selection(full,lengths,ids)
    gate(all(valid) and (not ties or boundary_ties[0]), "stock oracle")
    if (direct or reuse) and expected_dispatch:
        actual = score(q,(key,scales),weights,ks,ke,width,direct_bf16=direct,key_reuse=reuse)
        gate(all(torch.equal(full[i,:n].view(torch.int32),actual[i,:n].view(torch.int32))
                 for i,n in enumerate(lengths)), "candidate scorer live FP32 bits")
        del actual
    if selective:
        # Stock A/A must itself have an identical selected set. A different
        # valid tied set is not acceptable evidence of mathematical parity.
        for _ in range(2):
            full_aa,ids_aa = stock()
            gate(all(torch.equal(full[i,:n].view(torch.int32),full_aa[i,:n].view(torch.int32))
                     for i,n in enumerate(lengths)), "stock A/A score bits")
            gate(unique_sets_equal(ids,ids_aa,[False]*rows), "stock A/A tied set")
            del full_aa,ids_aa
    compare_ties = [False]*rows if selective else boundary_ties
    guarded_mode = "guarded-rows" if selective else "guarded"
    if shadow:
        candidate("shadow-rows" if selective else "shadow")
        good, t = row_selection(full,lengths,out)
        gate(all(good) and t == boundary_ties and unique_sets_equal(ids,out,compare_ties),
             "shadow selection")
    candidate(guarded_mode)
    good, t = row_selection(full,lengths,out)
    gate(all(good) and t == boundary_ties and unique_sets_equal(ids,out,compare_ties),
         "guarded selection")
    del full, ids

    def timed(fn):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        elapsed = torch.tensor((time.perf_counter()-start)*1000/repeats,device=device)
        dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
        return float(elapsed)

    # Measure the previous sharded candidate as well as the full stock
    # baseline so the incremental streaming cost is not hidden by TP8.
    # Same preallocated output and relative-end construction as the real
    # native path. Do not charge only stock for allocating/filling IDs.
    base = timed(lambda: stock(out))
    dense = base if local_pair else timed(lambda: run_window(
        guarded_mode,q,(key,scales),weights,ks,ke,width,out,"auto",tp,
        direct_bf16=direct,key_reuse=reuse))
    stream = timed(lambda: run_window(guarded_mode,q,(key,scales),weights,ks,ke,
                                      width,out,"auto",tp,direct_bf16=direct,key_reuse=reuse,
                                      score_block=score_block)) if fused_score else None
    new = timed(lambda: candidate(guarded_mode))
    if tp.rank_in_group == 0:
        print(dict(rows=rows,width=width,forced_tie=ties,cutoff_ties=sum(boundary_ties),
                   mode="local-pair" if local_pair else guarded_mode,direct_bf16=direct,key_reuse=reuse,
                   local_pair=local_pair,zero_start=zero_start,
                   score_block=score_block,streaming=bool(score_block),fused_score=fused_score,
                   long_context_only=long_context_only,policy_eligible=expected_dispatch,
                   dynamic_certificate=dynamic_certificate,
                   compact_certificate=compact_certificate,
                   streaming_shard_ms=stream,fusion_speedup=stream/new if stream is not None else None,
                   stock_ms=base,dense_shard_ms=None if local_pair else dense,
                   guarded_ms=None if local_pair else new,local_pair_ms=new if local_pair else None,
                   speedup=base/new,
                   incremental_speedup=dense/new,
                   component_gate=("PASS_STOCK_BYPASS" if not expected_dispatch else
                                   ("PASS_STRICT_SET" if selective else "PASS_EXACT_SET")),
                   deployment_gate="PENDING_REAL_MODEL"),flush=True)


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,nargs="+",default=[32,33,128])
    p.add_argument("--widths",type=int,nargs="+",default=[32768,262144])
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--shadow",action="store_true")
    p.add_argument("--ties",action="store_true")
    p.add_argument("--selective",action="store_true",help="strict tied-set parity; stock A/A must pass")
    p.add_argument("--direct-bf16",action="store_true")
    p.add_argument("--key-reuse",action="store_true")
    p.add_argument("--score-block",type=int,choices=[0,8192,16384,32768,65536,131072],default=0)
    p.add_argument("--fused-score",action="store_true")
    p.add_argument("--long-context-only",action="store_true")
    p.add_argument("--dynamic-certificate",action="store_true")
    p.add_argument("--compact-certificate",action="store_true")
    p.add_argument("--local-pair",action="store_true")
    p.add_argument("--zero-start",action="store_true",
                   help="exercise the proven C1 zero-start metadata path; local pair only")
    a = p.parse_args()
    if a.zero_start and not a.local_pair:
        p.error("--zero-start requires --local-pair")
    if a.local_pair and (not a.selective or not a.shadow or not a.key_reuse or a.direct_bf16
                         or a.score_block or a.fused_score or a.long_context_only or a.dynamic_certificate
                         or a.compact_certificate):
        p.error("local pair requires isolated --shadow --selective --key-reuse")
    if a.dynamic_certificate and a.compact_certificate:
        p.error("qualify dynamic and compact separately")
    if (a.dynamic_certificate or a.compact_certificate) and (not a.selective or a.score_block or a.fused_score):
        p.error("dynamic or compact certificate requires dense --selective")
    if a.long_context_only and (not a.selective or not a.key_reuse or a.direct_bf16
                                or a.score_block or a.fused_score):
        p.error("long-context policy requires isolated --selective --key-reuse")
    if a.fused_score and (not a.score_block or a.key_reuse):
        p.error("fused score requires score block and excludes paired key reuse")
    if a.score_block and (not a.selective or not a.shadow or min(a.widths)<4*a.score_block):
        p.error("streaming qualification requires --selective --shadow and every width >= 4 blocks")
    if min(a.rows)<(8 if a.selective else 32) or max(a.rows)>12288 or min(a.widths)<4096 or a.repeats<1:
        p.error("unsupported prefill shape or repeat count")
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability() == (8,0)
    device = torch.device("cuda",rank)
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=8,pipeline_model_parallel_size=1)
            init_workspace_manager(device)
            tp = get_tp_group()
            if not a.local_pair:
                check_certificate(device)
            for width in a.widths:
                for rows in a.rows:
                    run(tp,rows,width,a.repeats,a.shadow,selective=a.selective,direct=a.direct_bf16,reuse=a.key_reuse,score_block=a.score_block,fused_score=a.fused_score,long_context_only=a.long_context_only,dynamic_certificate=a.dynamic_certificate,compact_certificate=a.compact_certificate,local_pair=a.local_pair,zero_start=a.zero_start)
                    if a.ties:
                        run(tp,rows,width,a.repeats,a.shadow,ties=True,
                            selective=a.selective,direct=a.direct_bf16,reuse=a.key_reuse,score_block=a.score_block,fused_score=a.fused_score,long_context_only=a.long_context_only,dynamic_certificate=a.dynamic_certificate,compact_certificate=a.compact_certificate,local_pair=a.local_pair,zero_start=a.zero_start)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
