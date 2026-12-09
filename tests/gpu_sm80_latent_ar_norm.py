#!/usr/bin/env python3
"""TP8 custom-IPC latent norm vs the actual pinned RMSNorm backend."""
import os
import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel, get_tp_group,
    graph_capture, destroy_model_parallel, destroy_distributed_environment,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from gpu_sm80_marlin_qdq import same_bits


def main():
    rank=int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==8
    assert os.environ.get("KIMI_SM80_TP_AR")=="custom"
    assert os.environ.get("KIMI_SM80_LATENT_AR_NORM")=="1"
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    assert torch.cuda.get_device_capability(device)==(8,0)
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=8,pipeline_model_parallel_size=1)
            tp=get_tp_group()
            comm=tp.device_communicator
            assert comm._sm80_latent_ar_norm and comm._sm80_tp_ar=="custom"
            torch.manual_seed(2000+rank)
            for width in (256,512,1536,2048,7168):
                norm=RMSNorm(width,eps=1e-6,dtype=torch.bfloat16).to(device)
                norm.weight.data.copy_(torch.linspace(.5,1.5,width,device=device).bfloat16())
                for rows in (1,2,3,4,5,6,7,8):
                    x=torch.randn(rows,width,device=device,dtype=torch.bfloat16)
                    def old():
                        return norm(tp.all_reduce(x))
                    def new():
                        out=comm.ca_comm.try_sm80_latent_ar_norm(x,norm.weight,norm.variance_epsilon)
                        assert out is not None
                        return out
                    def gate(a,b):
                        ok=torch.tensor(int(same_bits(a,b) and bool(torch.isfinite(b).all())),
                                        device=device,dtype=torch.int32)
                        dist.all_reduce(ok,op=dist.ReduceOp.MIN)
                        if not ok.item():
                            raise RuntimeError(f"AR+RMSNorm bitwise mismatch {rows=} {width=}")
                    gate(old(),new())
                    graphs=[]
                    for fn in (old,new):
                        g=torch.cuda.CUDAGraph()
                        torch.cuda.synchronize()
                        with graph_capture(device) as ctx:
                            with torch.cuda.graph(g,stream=ctx.stream):
                                y=fn()
                        graphs.append((g,y))
                    for _ in range(3):
                        x.normal_()
                        for g,_ in graphs: g.replay()
                        gate(graphs[0][1],graphs[1][1])
                    times=[]
                    for g,_ in graphs:
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize()
                        start.record()
                        for _ in range(100): g.replay()
                        end.record()
                        end.synchronize()
                        t=torch.tensor(start.elapsed_time(end)*10,device=device)
                        dist.all_reduce(t,op=dist.ReduceOp.MAX)
                        times.append(t.item())
                    if rank==0: print(dict(rows=rows,width=width,stock_us=times[0],fused_us=times[1]),flush=True)
                    del graphs,g,y
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    if rank==0: print("LATENT_AR_NORM_BITWISE_PASS")


if __name__=="__main__":
    with torch.inference_mode(): main()
