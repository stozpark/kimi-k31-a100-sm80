"""Single-A100 native gather versus direct-page prefill qualification."""
import argparse
import time

import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment, initialize_model_parallel,
    destroy_model_parallel, destroy_distributed_environment,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as dense_scores
from vllm.v1.attention.ops.sm80_prefill_paged import paged_scores, run_chunk
from vllm.v1.attention.ops.sm80_indexer_audit import row_selection, unique_sets_equal
from vllm.v1.worker.workspace import init_workspace_manager


def run(rows, width, page, repeats, forced_tie=False):
    device = torch.device("cuda")
    total = width-3
    pages = (total+page-1)//page
    nphys = pages+7
    capacity = pages*page
    torch.manual_seed(2027)
    raw = torch.empty((nphys,page*132+64),dtype=torch.uint8,device=device)
    payload = raw[:,:page*132]
    # All finite E4M3FN byte patterns, including both zeros and subnormals.
    bits = torch.randint(0,254,(nphys,page*128),dtype=torch.int16,device=device)
    payload[:,:page*128].copy_((bits+(bits>=127).to(torch.int16)).to(torch.uint8))
    del bits
    scales = torch.exp2(torch.randint(-5,2,(nphys,page),device=device).float())
    payload[:,page*128:].copy_(scales.view(torch.uint8))
    cache = payload.reshape(nphys,page,132)
    mapping = torch.randperm(nphys,device=device)[:pages].to(torch.int32)
    table = torch.cat((mapping,torch.tensor([-1,nphys+9],dtype=torch.int32,device=device)))[None,:]
    cu = torch.tensor([0,total],dtype=torch.int32,device=device)
    ks = torch.zeros(rows,dtype=torch.int32,device=device)
    ke = (total-torch.arange(rows-1,-1,-1,device=device,dtype=torch.int32)).clamp_min(0)
    if rows>=5:
        ke[:2] = torch.tensor([0,17],device=device,dtype=torch.int32)
    q = torch.randn(rows,32,128,device=device).to(torch.float8_e4m3fn)
    w = torch.rand(rows,32,device=device)
    if forced_tie:
        w[-1].zero_()
    out = torch.full((rows,2048),-1,dtype=torch.int32,device=device)
    kbuf = torch.empty((capacity,128),dtype=torch.float8_e4m3fn,device=device)
    sbuf = torch.empty((capacity,4),dtype=torch.uint8,device=device)
    calls = 0

    def gather():
        nonlocal calls
        calls += 1
        ops.cp_gather_indexer_k_quant_cache(cache,kbuf,sbuf,table,cu)
        return kbuf,sbuf.view(torch.float32).squeeze(-1)

    kv = gather()
    # Independent logical-to-physical page permutation checks native gather.
    expected = payload.index_select(0,mapping.long())
    assert torch.equal(kbuf[:total].view(torch.uint8),
                       expected[:,:page*128].contiguous().reshape(-1,128)[:total])
    assert torch.equal(sbuf[:total],
                       expected[:,page*128:].contiguous().reshape(-1,4)[:total])
    del expected

    full = dense_scores(q,kv,w,ks,ke,width)
    direct = paged_scores(q,cache,w,ke,table,width)
    lengths = ke.tolist()
    for i,n in enumerate(lengths):
        assert torch.equal(full[i,:n].view(torch.int32),direct[i,:n].view(torch.int32)), (
            rows,width,page,i,"live FP32 bits differ")
    del direct
    selector = get_indexer_topk("auto")
    window = min(7,rows)
    args = (q,cache,w,table,cu,ks,ke,width,capacity,window,out,"auto",gather)

    def stock():
        kv = gather()
        out.fill_(-1)
        for lo in range(0,rows,window):
            hi = min(lo+window,rows)
            logits = dense_scores(q[lo:hi],kv,w[lo:hi],ks[lo:hi],ke[lo:hi],width)
            selector.forward_prefill(logits,None,ke[lo:hi],out[lo:hi],2048)

    stock()
    reference = out.clone()
    good,ties = row_selection(full,lengths,reference)
    assert all(good)
    if forced_tie:
        assert ties[-1]
    before = calls
    assert run_chunk("shadow",*args,layer_name="synthetic")
    assert calls == before+1
    valid,observed_ties = row_selection(full,lengths,out)
    assert all(valid) and observed_ties==ties and unique_sets_equal(reference,out,ties)
    out.fill_(-77)
    before = calls
    handled = run_chunk("guarded",*args)
    assert calls == before
    if any(ties):
        assert not handled and bool((out==-77).all()), "ambiguous chunk was published"
    elif handled:
        assert unique_sets_equal(reference,out,[False]*rows), "accepted set differs"
    else:
        raise AssertionError("unexpected rejection on unique stock cutoff")
    del full,reference

    def candidate_with_fallback():
        if not run_chunk("guarded",*args):
            stock()

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter()-t)*1000/repeats

    base_ms = timed(stock)
    new_ms = timed(candidate_with_fallback)
    print(dict(rows=rows,width=width,page=page,forced_tie=forced_tie,
               cutoff_ties=sum(ties),guarded_accepted=handled,
               native_gather_stock_ms=base_ms,paged_with_fallback_ms=new_ms,
               speedup=base_ms/new_ms,component_gate="PASS",
               deployment_gate="PENDING_REAL_MODEL"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,nargs="+",default=[1,5,16])
    p.add_argument("--widths",type=int,nargs="+",default=[32768,262144,1048576])
    p.add_argument("--pages",type=int,nargs="+",default=[32,64,128])
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--ties",action="store_true")
    a=p.parse_args()
    if min(a.rows)<1 or min(a.widths)<4096 or a.repeats<1 or any(
            page not in (32,64,128) for page in a.pages):
        p.error("unsupported test shape")
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_capability()==(8,0)
    init_distributed_environment(world_size=1,rank=0,local_rank=0,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1)
            init_workspace_manager(torch.device("cuda",0))
            for width in a.widths:
                for page in a.pages:
                    for rows in a.rows:
                        run(rows,width,page,a.repeats,a.ties)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__=="__main__":
    main()
