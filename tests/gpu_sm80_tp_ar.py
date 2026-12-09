#!/usr/bin/env python3
"""Single-node TP8 parity and graph latency. Launch separately per AR policy."""
import os
import statistics
import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel,
    get_tp_group, graph_capture, destroy_model_parallel,
    destroy_distributed_environment,
)

def main():
    rank=int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==8
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    assert torch.cuda.get_device_capability(device)==(8,0)
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=8,
                                      pipeline_model_parallel_size=1)
            tp=get_tp_group()
            comm=tp.device_communicator
            expected=os.environ.get("KIMI_SM80_TP_AR","auto")
            assert comm._sm80_tp_ar==expected
            for rows in (1,2,3,4,5,8):
                for width in (2048,4096,7168,8192):
                    x=torch.full((rows,width),rank+1,dtype=torch.bfloat16,device=device)
                    torch.testing.assert_close(tp.all_reduce(x),torch.full_like(x,36),rtol=0,atol=0)
                    g=torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with graph_capture(device) as ctx:
                        with torch.cuda.graph(g,stream=ctx.stream):
                            y=tp.all_reduce(x)
                    for value in (1,2):
                        x.fill_(rank+value)
                        g.replay()
                        torch.testing.assert_close(y,torch.full_like(y,28+8*value),rtol=0,atol=0)
                    samples=[]
                    for _ in range(5):
                        torch.cuda.synchronize()
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(100): g.replay()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end)*10)
                    worst=torch.tensor(statistics.median(samples),device=device)
                    dist.all_reduce(worst,op=dist.ReduceOp.MAX)
                    if rank==0: print(dict(policy=expected,rows=rows,width=width,
                        worst_rank_median_us=worst.item()),flush=True)
                    del g,y,x
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()

if __name__=="__main__": main()
