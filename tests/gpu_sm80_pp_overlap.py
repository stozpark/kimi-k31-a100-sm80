"""Real NCCL variable-width PP wire/ring qualification; no model checkpoint.

Run under torchrun with NCCL_LAUNCH_ORDER_IMPLICIT=1 and an external timeout.
Single-node TP2/PP3 is a component gate, not multi-node TP8 qualification.
"""
import argparse
import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm.distributed import (
    init_distributed_environment, initialize_model_parallel,
    destroy_model_parallel, destroy_distributed_environment,
    get_pp_group, get_tp_group,
)
from vllm.distributed.parallel_state import get_world_group
from vllm.distributed.pp_transport.sm80_pp_layout import fields_of
from vllm.distributed.pp_transport.sm80_pp_overlap import OverlapPP, eligible_rows


def make_tensors(rows, device):
    return {
        "hidden_states": torch.empty((rows,128),dtype=torch.bfloat16,device=device),
        "aux": torch.empty((rows,33),dtype=torch.float32,device=device),
        "positions": torch.empty((rows,1),dtype=torch.int64,device=device),
    }


def fill(tensors, step):
    rows = tensors["positions"].shape[0]
    device = tensors["positions"].device
    # Compare raw bits, including arbitrary BF16/FP32 encodings.
    tensors["hidden_states"].view(torch.int16).copy_(
        (torch.arange(rows*128,device=device,dtype=torch.int32)+step*1301)
        .to(torch.int16).reshape(rows,128))
    tensors["aux"].view(torch.int32).copy_(
        (torch.arange(rows*33,device=device,dtype=torch.int32)*103+step*2003)
        .reshape(rows,33))
    tensors["positions"].copy_(
        (torch.arange(rows,device=device,dtype=torch.int64)+step*100003).reshape(rows,1))


@torch.inference_mode()
def run(transport, mode, schedule, compute_repeats, device):
    pp, tp = transport.transport.pp, transport.transport.tp
    world = get_world_group()
    limit = transport.transport.max_rows
    scratch = make_tensors(limit,device)
    expected = make_tensors(limit,device)
    ok = torch.ones((),dtype=torch.bool,device=device)
    work = torch.ones((512,512),dtype=torch.bfloat16,device=device)
    result = torch.empty_like(work)
    old_handles = []
    n_overlap = 0
    dist.barrier(group=world.cpu_group)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step,rows in enumerate(schedule):
        for handle in old_handles:
            handle.wait()
        old_handles = []
        eligible = eligible_rows(SimpleNamespace(
            total_num_scheduled_tokens=rows,num_scheduled_tokens={"r":rows},
            scheduled_spec_decode_tokens={}),limit)
        active = mode != "stock" and eligible
        n_overlap += int(active)
        if not active:
            transport.drain()
        local = {k:t[:rows] for k,t in scratch.items()}
        reference = {k:t[:rows] for k,t in expected.items()}
        if not pp.is_first_rank:
            if active:
                wire = transport.recv(rows).tensors
            else:
                wire, handles, callbacks = pp.irecv_tensor_dict(all_gather_group=tp)
                for handle in handles:
                    handle.wait()
                for fn in callbacks:
                    fn()
            fill(reference,step)
            for key, tensor in local.items():
                actual = wire[key]
                ok &= (actual.view(torch.uint8)==reference[key].view(torch.uint8)).all()
                tensor.copy_(actual)
        else:
            fill(local,step)

        # Synthetic compute only; no change to the transmitted bytes.
        for _ in range(compute_repeats):
            torch.mm(work,work,out=result)

        if not pp.is_last_rank:
            if active:
                transport.send(local,rows)
                if mode == "serialized":
                    transport.drain()
                # Stress the contract: overwrite the model-owned buffer
                # immediately after pack, while the wire snapshot may be live.
                for tensor in local.values():
                    tensor.zero_()
            else:
                old_handles = pp.isend_tensor_dict(local,all_gather_group=tp)[1:]
    for handle in old_handles:
        handle.wait()
    transport.drain()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    # All communication is drained before host-level cross-rank reduction.
    stats = [None]*world.world_size
    dist.all_gather_object(stats,(bool(ok),elapsed,n_overlap),group=world.cpu_group)
    assert all(s[0] for s in stats), ("wire corruption",mode,stats)
    assert len({s[2] for s in stats})==1
    return max(s[1] for s in stats), n_overlap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp",type=int,default=2)
    p.add_argument("--pp",type=int,default=3)
    p.add_argument("--max-rows",type=int,default=4096)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--compute-repeats",type=int,default=4)
    a=p.parse_args()
    if not 32<=a.max_rows<=16384 or a.repeats<1 or a.pp<2 or a.tp<2 or a.compute_repeats<0:
        p.error("invalid shape")
    rank=int(os.environ["RANK"])
    local_rank=int(os.environ["LOCAL_RANK"])
    world_size=int(os.environ["WORLD_SIZE"])
    assert world_size==a.tp*a.pp
    torch.cuda.set_device(local_rank)
    device=torch.device("cuda",local_rank)
    assert torch.cuda.get_device_capability(device)==(8,0)
    init_distributed_environment(world_size=world_size,rank=rank,local_rank=local_rank,
                                 distributed_init_method="env://",backend="nccl")
    transport=None
    try:
        initialize_model_parallel(tensor_model_parallel_size=a.tp,pipeline_model_parallel_size=a.pp)
        pp,tp=get_pp_group(),get_tp_group()
        persistent=make_tensors(a.max_rows,device)
        edge=SimpleNamespace(fields=fields_of(persistent))
        owner=SimpleNamespace(pp=pp,tp=tp,max_rows=a.max_rows,persistent=persistent,
            send_edge=None if pp.is_last_rank else edge,
            recv_edge=None if pp.is_first_rank else edge)
        transport=OverlapPP(owner,device)
        # Ring wrap, split/unsplit layouts, max width, and stock transitions.
        widths=[9,17,32,a.max_rows,a.max_rows-1,13,8,9,11,a.max_rows,1,19,21,23]
        schedule=widths*a.repeats
        times={}
        for mode in ("stock","serialized","overlap"):
            run(transport,mode,widths,a.compute_repeats,device)
            seconds,active=run(transport,mode,schedule,a.compute_repeats,device)
            times[mode]=seconds
            if rank==0:
                print(dict(mode=mode,steps=len(schedule),overlap_steps=active,
                           seconds=seconds,wire_gate="PASS_BITWISE"),flush=True)
        if rank==0:
            print(dict(stock_speedup=times["stock"]/times["overlap"],
                       overlap_only_speedup=times["serialized"]/times["overlap"],
                       component_gate="PASS_WIRE",
                       deployment_gate="PENDING_REAL_MODEL_AND_MULTI_NODE"),flush=True)
    finally:
        if transport is not None:
            transport.close()
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__=="__main__":
    main()
