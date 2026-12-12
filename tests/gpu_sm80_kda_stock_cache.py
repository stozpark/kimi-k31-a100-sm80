#!/usr/bin/env python3
"""Single-A100 stock recurrent KDA cache-hint or V-tile parity and timing."""
import argparse
import os
import statistics

import torch
from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import (
    fused_recurrent_kda_fwd,
)

MODES = ("stock", "stream-store", "stream-rw")
BF = torch.bfloat16
W = 5
D = 128
SLOTS = 8


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    return graph


def same(a,b,label):
    dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), label
    assert torch.equal(a.contiguous().view(dtype),b.contiguous().view(dtype)), label


def case(h, id_dtype, layers, repeats, experiment):
    if experiment == "vtile":
        assert h in (6,12,24,48), "unsupported stock BV4 head count"
        modes = ("stock","8") if h == 6 else ("stock","8","16")
    else:
        modes = MODES
    device = "cuda"
    inner = h*D*D
    # Exercise padded slot and output strides, not only contiguous tensors.
    state0 = torch.randn(SLOTS, inner+16, device=device, dtype=torch.float32)*.025
    qkv = torch.randn(1,W,3*h*D, device=device, dtype=BF)*.25
    q,k,v = [x.view(1,W,h,D) for x in qkv.split(h*D,dim=-1)]
    g = torch.randn(1,W,h,D, device=device, dtype=BF)*.25
    beta = torch.randn(1,W,h, device=device, dtype=BF)
    a = torch.randn(h, device=device, dtype=torch.float32)*.15
    dt = torch.randn(h*D, device=device, dtype=torch.float32)*.1
    cu = torch.tensor([0,W],device=device,dtype=id_dtype)
    idx = torch.arange(1,W+1,device=device,dtype=id_dtype)[None,:]
    acc = torch.ones(1,device=device,dtype=id_dtype)
    sentinel = -7.0

    def allocate():
        return (state0.clone(),torch.full((1,W,h*D+16),sentinel,device=device,dtype=BF))

    def run(mode, backing, output):
        st = backing[:,:inner].view(SLOTS,h,D,D)
        y = output[:,:,:h*D].view(1,W,h,D)
        result, returned = fused_recurrent_kda_fwd(
            q,k,v,g,beta,initial_state=st,cu_seqlens=cu,
            ssm_state_indices=idx,num_accepted_tokens=acc,A_log=a,
            dt_bias=dt,lower_bound=-5.,use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,out=y,
            state_cache_mode=mode if experiment == "cache" else "stock",
            stock_vtile=mode if experiment == "vtile" else "stock")
        assert returned is st and result is y

    canonical = [1,2,3,4,5]
    cases = [(length,accepted,canonical) for length in range(1,W+1)
             for accepted in range(1,W+1)]
    cases += [(0,1,canonical),(W,1,[0,2,3,4,5]),
              (W,1,[-1,2,3,4,5]),(W,1,[SLOTS,2,3,4,5]),
              (W,1,[1,0,-1,SLOTS,5]),(W,1,[1,1,3,3,5]),
              (W,0,canonical),(W,W+1,canonical)]

    def metadata(length,accepted,indices):
        cu[1] = length
        acc[0] = accepted
        idx.copy_(torch.tensor([indices],device=device,dtype=id_dtype))

    def verify(arms,length,accepted,indices,label):
        ref = arms["stock"]
        for mode in modes[1:]:
            for x,y,name in zip(arms[mode],ref,("whole_state","whole_output")):
                same(x,y,f"{label}/{mode}/{name}/L={length}/A={accepted}")
        st,y = ref
        same(st[:,inner:],state0[:,inner:],"state stride padding")
        for slot in (0,6,7):
            same(st[slot],state0[slot],"unused slot")
        assert bool((y[:,:,h*D:] == sentinel).all())
        assert bool((y[:,length:,:] == sentinel).all()), "unowned trailing output"
        invalid_initial = not (1 <= accepted <= W) or not (
            0 < indices[accepted-1] < SLOTS)
        if length and invalid_initial:
            assert bool((y[:,:length,:h*D] == 0).all())

    # Same input and full cache bits, first eager then persistent graph replay.
    for length,accepted,indices in cases:
        metadata(length,accepted,indices)
        arms = {mode:allocate() for mode in modes}
        for mode in modes:
            run(mode,*arms[mode])
        verify(arms,length,accepted,indices,"eager")

    metadata(W,1,canonical)
    arms = {mode:allocate() for mode in modes}
    graphs = {mode:capture(lambda mode=mode:run(mode,*arms[mode])) for mode in modes}
    for st,y in arms.values():
        st.copy_(state0)
        y.fill_(sentinel)
    for length,accepted,indices in cases:
        metadata(length,accepted,indices)
        qkv.copy_(torch.randn_like(qkv)*.25)
        g.copy_(torch.randn_like(g)*.25)
        beta.copy_(torch.randn_like(beta))
        for mode in modes:
            arms[mode][1].fill_(sentinel)
            graphs[mode].replay()
        verify(arms,length,accepted,indices,"replay")
    print(dict(gate="PASS_STOCK_KDA_"+experiment.upper()+"_BITS",heads=h,id_dtype=str(id_dtype),
               eager_cases=len(cases),replay_cases=len(cases)),flush=True)

    metadata(W,1,canonical)
    # Initial slot is one of the five destination slots, so unique bytes
    # are W (not W+1) slots per layer. Exceed A100's nominal 40 MiB L2.
    unique_bytes = layers*W*inner*4
    assert unique_bytes > 40*1024**2, "increase independent layers for cold sweep"
    bank = [allocate() for _ in range(layers)]
    def sweep(mode):
        for st,y in bank:
            run(mode,st,y)
    graphs = {mode:capture(lambda mode=mode:sweep(mode)) for mode in modes}
    samples = {mode:[] for mode in modes}
    for i in range(6):
        offset = i % len(modes)
        for mode in modes[offset:]+modes[:offset]:
            for st,y in bank:
                st.copy_(state0); y.fill_(sentinel)
            graphs[mode].replay()
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graphs[mode].replay()
            end.record(); end.synchronize()
            samples[mode].append(start.elapsed_time(end)*1000/(layers*repeats))
    med = {mode:statistics.median(samples[mode]) for mode in modes}
    print(dict(experiment=experiment,heads=h,id_dtype=str(id_dtype),unique_state_bytes=unique_bytes,
               logical_state_io_bytes=layers*(W+1)*inner*4,
               us_per_layer=med,raw_samples=samples,
               speedup={mode:med["stock"]/med[mode] for mode in modes}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=["cache","vtile"],default="cache")
    p.add_argument("--heads",type=int,nargs="+",default=[6,12])
    p.add_argument("--layers",type=int,default=24)
    p.add_argument("--repeats",type=int,default=10)
    args=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert args.layers>0 and args.repeats>0
    os.environ["KIMI_SM80_FUSED_KDA_VERIFY"]="0"
    os.environ.pop("KIMI_SM80_FUSION_PLAN",None)
    os.environ.pop("KIMI_SM80_KDA_STOCK_STATE_CACHE",None)
    os.environ.pop("KIMI_SM80_KDA_STOCK_VTILE",None)
    torch.manual_seed(20261212)
    with torch.inference_mode():
        for h in args.heads:
            for dtype in (torch.int32,torch.int64):
                case(h,dtype,args.layers,args.repeats,args.experiment)
    print("PASS_COMPONENT_GATE; full model qualification pending",flush=True)


if __name__=="__main__":
    main()
