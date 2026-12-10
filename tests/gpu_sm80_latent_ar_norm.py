#!/usr/bin/env python3
"""TP8 one-stage custom IPC + vllm_c RMSNorm bitwise/graph qualification."""
import argparse
import os
import statistics
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm import ir
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel, get_tp_group,
    graph_capture, destroy_model_parallel, destroy_distributed_environment,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.kimi_k3.nvidia.latent_moe_runner import LatentMoERunner
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    _can_use_flashinfer, flashinfer_trtllm_fused_allreduce_norm,
)
from gpu_sm80_marlin_qdq import same_bits


def require_all(ok, device, label):
    result = torch.tensor(int(ok), dtype=torch.int32, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MIN)
    if not result.item():
        raise RuntimeError(label)


def capture(fn, device):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with graph_capture(device) as ctx:
        with torch.cuda.graph(g, stream=ctx.stream):
            result = fn()
    return g, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths", type=int, nargs="+", default=[256,512,1536,2048,3584,7168,8192])
    p.add_argument("--rows", type=int, nargs="+", default=list(range(1,9)))
    p.add_argument("--replays", type=int, default=100)
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    assert os.environ.get("KIMI_SM80_TP_AR") == "custom"
    assert os.environ.get("KIMI_SM80_LATENT_AR_NORM") == "1"
    assert os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO") == "1stage"
    torch.cuda.set_device(rank)
    device = torch.device("cuda",rank)
    assert torch.cuda.get_device_capability(device) == (8,0)
    assert all(256<=w<=8192 and w%256==0 for w in a.widths)
    assert all(1<=r<=8 for r in a.rows) and a.replays>0
    config = VllmConfig()
    # Synthetic component control deliberately selects the matching provider.
    # Serving does NOT force this priority; incompatible startup is rejected.
    config.kernel_config.ir_op_priority.rms_norm = ["vllm_c", "native"]
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(config), ir.ops.rms_norm.set_priority(["vllm_c","native"]):
            initialize_model_parallel(tensor_model_parallel_size=8,pipeline_model_parallel_size=1)
            tp = get_tp_group()
            comm = tp.device_communicator
            assert comm._sm80_latent_ar_norm and comm._sm80_tp_ar == "custom"
            torch.manual_seed(2000+rank)
            runner = SimpleNamespace(moe_config=SimpleNamespace(tp_size=8))
            for width in a.widths:
                norm = RMSNorm(width,eps=1e-6,dtype=torch.bfloat16).to(device)
                norm.weight.data.copy_(torch.linspace(.5,1.5,width,device=device).bfloat16())
                for rows in a.rows:
                    x = torch.randn(rows,width,device=device,dtype=torch.bfloat16)
                    assert ir.ops.rms_norm.dispatch(x,norm.weight.data,norm.variance_epsilon,None).provider == "vllm_c"
                    if flashinfer_trtllm_fused_allreduce_norm is not None:
                        assert not _can_use_flashinfer(x,8)[0], "test requires ordinary latent control"

                    def old():
                        return norm(tp.all_reduce(x))

                    def new():
                        out = comm.ca_comm.try_sm80_latent_ar_norm(x,norm.weight,norm.variance_epsilon)
                        assert out is not None, "candidate fell back"
                        return out

                    def integrated():
                        return LatentMoERunner.allreduce_norm_latent_out(runner,x,norm)

                    def gate(lhs,rhs,label):
                        require_all(same_bits(lhs,rhs) and bool(torch.isfinite(rhs).all()),device,
                                    f"{label}: {rows=} {width=}")

                    gate(old(),new(),"eager")
                    # Assert the integration really calls the new op and that
                    # native IR provider never enters the fused collective.
                    with patch.object(comm.ca_comm,"try_sm80_latent_ar_norm",
                                      wraps=comm.ca_comm.try_sm80_latent_ar_norm) as spy:
                        gate(old(),integrated(),"runtime integration")
                        require_all(spy.call_count==1,device,"integration did not select fusion")
                    with ir.ops.rms_norm.set_priority(["native"]):
                        with patch.object(comm.ca_comm,"try_sm80_latent_ar_norm",
                                          wraps=comm.ca_comm.try_sm80_latent_ar_norm) as spy:
                            gate(old(),integrated(),"native provider fallback")
                            require_all(spy.call_count==0,device,"native provider entered CUDA fusion")

                    g0,y0 = capture(old,device)
                    g1,y1 = capture(new,device)
                    for kind in ("normal","zero","rank_cancellation","tiny","normal"):
                        if kind == "zero":
                            x.zero_()
                        elif kind == "rank_cancellation":
                            # Absolute rank order matters: 2^25 + 1 - 2^25.
                            x.fill_((2.**25,1.,-(2.**25),0.,0.,0.,0.,0.)[rank])
                            x[:,1::2] *= -1
                        elif kind == "tiny":
                            x.normal_().mul_(1e-5)
                        else:
                            x.normal_()
                        # Alternate the call order and reuse the same IPC
                        # barriers with both graph grids. No rank-local skips.
                        g0.replay();g1.replay()
                        gate(y0,y1,kind)
                        g1.replay();g0.replay()
                        gate(y0,y1,kind+"/reverse")

                    x.normal_()
                    samples = [[],[]]
                    for rep in range(6):
                        for arm in ((0,1) if rep%2==0 else (1,0)):
                            g = (g0,g1)[arm]
                            torch.cuda.synchronize()
                            dist.barrier()
                            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            start.record()
                            for _ in range(a.replays):
                                g.replay()
                            end.record();end.synchronize()
                            us = torch.tensor(start.elapsed_time(end)*1000/a.replays,device=device)
                            dist.all_reduce(us,op=dist.ReduceOp.MAX)
                            samples[arm].append(us.item())
                    if rank==0:
                        old_us,new_us = map(statistics.median,samples)
                        print(dict(rows=rows,width=width,stock_us=old_us,fused_us=new_us,
                                   speedup=old_us/new_us,bitwise=True),flush=True)
                    del g0,g1,y0,y1,g
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    if rank==0:
        print("LATENT_AR_NORM_BITWISE_PASS; full-model gate pending",flush=True)


if __name__=="__main__":
    with torch.inference_mode():
        main()
