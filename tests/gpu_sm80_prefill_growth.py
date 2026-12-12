#!/usr/bin/env python3
"""One-arm cold/first and warm synthetic TP8 window diagnosis, no checkpoint.

Use a separate process and controlled Triton cache for each arm. Timing is
isolated window wall latency (max rank), not model TTFT or JIT-only time.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
    get_tp_group, destroy_model_parallel, destroy_distributed_environment)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_prefill_shard import run_window
from vllm.v1.attention.ops.sm80_prefill_local_pair import run_local_pair
from vllm.v1.worker.workspace import init_workspace_manager

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prefill_window_budget import windows


def probe(tp, a, width, w, key, scales):
    device=key.device
    rows=w['rows']
    torch.manual_seed(20261212)
    q=torch.randn(rows,32,128,device=device).to(torch.float8_e4m3fn)
    weights=torch.rand(rows,32,device=device)
    ks=torch.zeros(rows,dtype=torch.int32,device=device)
    ke=torch.arange(w['first_live'],w['last_live']+1,dtype=torch.int32,device=device)
    out=torch.full((rows,2048),-1,dtype=torch.int32,device=device)
    selector=get_indexer_topk('auto')

    def span(name):
        return torch.cuda.nvtx.range('SM80_PREFILL/'+name) if a.trace else nullcontext()

    def stock():
        with span('stock_metadata'):
            ends=(ke-ks).contiguous()
        with span('stock_score'):
            logits=score(q,(key,scales),weights,ks,ke,width)
        with span('stock_topk'):
            selector.forward_prefill(logits,None,ends,out,2048)

    def invoke():
        outcome={}
        handled=False
        if a.arm=='local-pair':
            handled=run_local_pair('active',q,(key,scales),weights,ks,ke,width,out,
                                   'auto',tp,zero_start=True,window_stats=outcome,trace=a.trace)
        elif a.arm.startswith('guarded-pair'):
            handled=run_window('guarded-rows',q,(key,scales),weights,ks,ke,width,out,
                'auto',tp,key_reuse=True,long_context_only=a.long_context_only,
                dynamic_certificate=a.arm.endswith('-dynamic'),
                compact_certificate=a.arm.endswith('-compact'),window_stats=outcome,trace=a.trace)
        if not handled:
            stock()
            outcome.setdefault('route','stock')
            outcome.setdefault('reason','control' if a.arm=='stock' else 'bypass')
        return outcome

    def one():
        # Identical output buffer initialization, outside the timed interval.
        out.fill_(-1)
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        start=time.perf_counter()
        outcome=invoke()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
        local=dict(rank=tp.rank_in_group,wall_ms=elapsed,**outcome)
        peers=[None]*tp.world_size
        dist.all_gather_object(peers,local,group=tp.cpu_group)
        assert len({(p['route'],p['reason']) for p in peers})==1, peers
        return dict(max_rank_wall_ms=max(p['wall_ms'] for p in peers),ranks=peers)

    first=one()
    warm=[one() for _ in range(a.repeats)]
    if tp.rank_in_group==0:
        print('SM80_PREFILL_GROWTH '+json.dumps(dict(label=a.label,arm=a.arm,
            width=width,window=w,budget_mib=a.budget_mib,batch_tokens=a.batch_tokens,
            long_context_only=a.long_context_only,trace=a.trace,first=first,warm=warm,
            warm_median_ms=median(x['max_rank_wall_ms'] for x in warm),
            status='DIAGNOSTIC_ONLY_NO_PARITY_OR_MODEL_GATE'),allow_nan=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['stock','local-pair','guarded-pair','guarded-pair-dynamic','guarded-pair-compact'],required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--widths',type=int,nargs='+',default=[32768,75481,150953,262144,524288,978841,1048576])
    p.add_argument('--batch-tokens',type=int,default=4096)
    p.add_argument('--budget-mib',type=int,default=512)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--long-context-only',action='store_true')
    p.add_argument('--trace',action='store_true')
    a=p.parse_args()
    if (min(a.widths)<4096 or max(a.widths)>1048576 or a.widths!=sorted(set(a.widths))
            or not 1<=a.batch_tokens<=12288 or not 1<=a.budget_mib<=2048 or a.repeats<1):
        p.error('invalid ordered width sweep or budget')
    if a.long_context_only and not a.arm.startswith('guarded-pair'):
        p.error('long-context-only applies to the sharded arm')
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8 and int(os.environ['RANK'])==rank
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    assert torch.cuda.get_device_capability()==(8,0)
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method='env://',backend='nccl')
    try:
        with set_current_vllm_config(VllmConfig()),torch.inference_mode():
            initialize_model_parallel(tensor_model_parallel_size=8,pipeline_model_parallel_size=1)
            init_workspace_manager(device)
            tp=get_tp_group()
            # No scorer, selector or certificate warmup before the first call.
            # First calls at later widths may reuse compilation from earlier ones.
            for width in a.widths:
                torch.manual_seed(20261213)
                key=torch.randn(width,128,device=device).to(torch.float8_e4m3fn)
                scales=torch.exp2(torch.randint(-4,1,(width,),device=device).float())
                final=[w for w in windows(width,a.batch_tokens,a.budget_mib*1024**2) if w['width']==width]
                probe(tp,a,width,final[0],key,scales)
                if final[-1]!=final[0]: probe(tp,a,width,final[-1],key,scales)
                del key,scales
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__=='__main__': main()
