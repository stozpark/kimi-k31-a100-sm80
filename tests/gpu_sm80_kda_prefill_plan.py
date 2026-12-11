"""Actual A100 KDA prefill exact metadata, Akk, output and FP32 state gate.

Component test only. Stock warms the shared autotune configuration first.
Separate real-model cold/warm TTFT and state qualification are still required.
"""
import argparse
import json
import time

import torch

from vllm.models.kimi_k3.nvidia.ops.sm80_kda_prefill_plan import build_plan
from vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk import (
    chunk_kda_with_fused_gate, fused_kda_gate_chunk_cumsum,
)
from vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk_intra import chunk_kda_fwd_intra
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices, prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd


def bits(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))


def assert_exact(a,b,label):
    assert len(a)==len(b)
    for i,(x,y) in enumerate(zip(a,b)):
        assert bits(x,y),(label,i)


def run(tokens,heads,dim,repeats,initial_nonzero):
    device=torch.device("cuda")
    torch.manual_seed(2027)
    shape=(1,tokens,heads,dim)
    q,k,v=[(torch.randn(shape,device=device,dtype=torch.float32)*.15).to(torch.bfloat16)
           for _ in range(3)]
    raw_g=torch.randn(shape,device=device,dtype=torch.bfloat16)
    raw_beta=torch.randn((1,tokens,heads),device=device,dtype=torch.bfloat16)
    a_log=torch.randn(heads,device=device,dtype=torch.float32)*.1
    bias=torch.randn(heads*dim,device=device,dtype=torch.float32)*.1
    state_shape=(1,heads,dim,dim)
    initial=(torch.randn(state_shape,device=device,dtype=torch.float32)*.01
             if initial_nonzero else torch.zeros(state_shape,device=device,dtype=torch.float32))
    cpu=torch.tensor([0,tokens],dtype=torch.int32)
    cu=cpu.to(device)
    cp_offsets=torch.tensor([64],dtype=torch.int32,device=device) if tokens>64 else None
    plans={mode:build_plan(mode,cpu,cu,tokens) for mode in ("metadata","metadata-store")}
    assert all(plans.values())
    for mode,plan in plans.items():
        assert bits(plan.indices,prepare_chunk_indices(cu,64)),mode
        assert bits(plan.offsets,prepare_chunk_offsets(cu,64)),mode

    # Check all Akk bytes, including the six formerly zero-filled upper
    # blocks. Aqk has intentionally unwritten upper elements; do not inspect
    # uninitialized storage there.
    qn,kn=l2norm_fwd(q.contiguous()),l2norm_fwd(k.contiguous())
    g,beta=fused_kda_gate_chunk_cumsum(raw_g,raw_beta,a_log,bias,
                                       lower_bound=-5.0,cu_seqlens=cu)
    def intra(plan):
        _,akk=chunk_kda_fwd_intra(qn,kn,g,beta,dim**-.5,cu_seqlens=cu,
                                 chunk_indices=None if plan is None else plan.indices,
                                 safe_gate=True,
                                 complete_akk_store=False if plan is None else plan.complete_store)
        return akk
    akk=intra(None)
    assert bits(akk,intra(None)),"stock A/A Akk mismatch"
    for mode,plan in plans.items():
        assert bits(akk,intra(plan)),(mode,"Akk mismatch")
    del akk,qn,kn,g,beta

    def forward(plan):
        out=torch.empty_like(v)
        cp=(torch.full(state_shape,-123.,device=device,dtype=torch.float32)
            if cp_offsets is not None else None)
        output,final=chunk_kda_with_fused_gate(
            q=q,k=k,v=v,raw_g=raw_g,raw_beta=raw_beta,A_log=a_log,g_bias=bias,
            initial_state=initial,output_final_state=True,lower_bound=-5.0,
            use_qk_l2norm_in_kernel=True,cu_seqlens=cu,out=out,
            checkpoint_state=cp,checkpoint_offsets=cp_offsets,prefill_plan=plan)
        assert final.dtype==torch.float32
        assert output.data_ptr()==out.data_ptr()
        return (output,final) if cp is None else (output,final,cp)

    reference=forward(None)
    assert_exact(reference,forward(None),"stock A/A")
    assert all(bool(torch.isfinite(x).all()) for x in reference)
    if cp_offsets is not None:
        assert not bool((reference[-1]==-123.).all()),"checkpoint never written"
    for mode,plan in plans.items():
        assert_exact(reference,forward(plan),mode)
    # Warm full calls including metadata construction for candidate and
    # fresh GPU cu identity for stock, so a cached plan does not hide
    # cross-forward setup costs. GPU event timings alone miss host waits.
    def measured(mode):
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(repeats):
            # A distinct view is equivalent to a fresh metadata object.
            new_cu=cu.view_as(cu)
            plan=build_plan(mode,cpu,new_cu,tokens) if mode!="off" else None
            out=torch.empty_like(v)
            chunk_kda_with_fused_gate(
                q=q,k=k,v=v,raw_g=raw_g,raw_beta=raw_beta,A_log=a_log,g_bias=bias,
                initial_state=initial,output_final_state=True,lower_bound=-5.0,
                use_qk_l2norm_in_kernel=True,cu_seqlens=new_cu,out=out,prefill_plan=plan)
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000/repeats
    times={mode:measured(mode) for mode in ("off","metadata","metadata-store")}
    print(json.dumps(dict(tokens=tokens,heads=heads,dim=dim,initial_nonzero=initial_nonzero,
                          checkpoint=cp_offsets is not None,ms=times,
                          component_gate="PASS_EXACT_AKK_OUTPUT_FP32_STATE")),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",nargs="+",type=int,default=[1,16,63,64,65,129,4096])
    p.add_argument("--heads",type=int,default=8)
    p.add_argument("--dim",type=int,default=128,choices=[64,128])
    p.add_argument("--repeats",type=int,default=10)
    a=p.parse_args()
    if min(a.tokens)<1 or a.heads<1 or a.repeats<1:
        p.error("positive shapes/repeats required")
    assert torch.cuda.get_device_capability()==(8,0)
    for tokens in a.tokens:
        for nonzero in (False,True):
            run(tokens,a.heads,a.dim,a.repeats,nonzero)
    print(json.dumps(dict(component_gate="PASS_KDA_PLAN",
                          deployment_gate="PENDING_REAL_MODEL")),flush=True)


if __name__=="__main__":
    main()
