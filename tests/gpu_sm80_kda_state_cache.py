#!/usr/bin/env python3
"""Single-A100 exact state-cache hint ablation. No checkpoint required."""
import argparse
import statistics

import torch
from vllm.models.kimi_k3.nvidia.ops.sm80_kda_verify import try_sm80_kda_verify

MODES = ("stock", "stream-store", "stream-rw")
BF = torch.bfloat16


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


def bit_equal(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, label
    dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
    assert torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), label
    assert torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype)), label


def case(heads, width, layout, tile, prep, layers, repeats):
    d = 128
    slots = width + 2
    channels = 3 * heads * d
    dev = "cuda"
    x = torch.randn(width, channels, dtype=BF, device=dev) * .25
    g = torch.randn(1, width, heads, d, dtype=BF, device=dev) * .25
    beta = torch.randn(1, width, heads, dtype=BF, device=dev)
    weight = torch.randn(channels, 4, dtype=torch.float32, device=dev) * .2
    a = torch.randn(heads, dtype=torch.float32, device=dev) * .15
    dt = torch.randn(heads*d, dtype=torch.float32, device=dev) * .1
    cu = torch.tensor([0,width], dtype=torch.int32, device=dev)
    idx = torch.arange(1,width+1,dtype=torch.int32,device=dev)[None,:]
    acc = torch.ones(1,dtype=torch.int32,device=dev)
    conv0 = (torch.randn(slots,width+2,channels,dtype=BF,device=dev).transpose(1,2)
             if layout == "SD" else
             torch.randn(slots,channels,width+2,dtype=BF,device=dev)) * .125
    # A complete FP32 cache, not a downcast or accepted-slot-only comparison.
    state0 = torch.randn(slots,heads,d,d,dtype=torch.float32,device=dev) * .05

    def call(mode, conv, state):
        out = try_sm80_kda_verify(x,weight,conv,g,beta,a,dt,state,cu,idx,acc,-5.,
                                  v_tile=tile,prep_mode=prep,state_cache_mode=mode)
        assert out is not None, "candidate must actually run"
        return out

    arms = {}
    for mode in MODES:
        cv, st = conv0.clone(), state0.clone()
        graph, y = capture(lambda: call(mode,cv,st))
        cv.copy_(conv0); st.copy_(state0)
        arms[mode] = (graph,y,cv,st)
    original = idx.clone()
    # Every accepted-state choice; shrink/grow the verification window in
    # the SAME capture. Test invalid/null initial slots and trailing padding.
    cases = [(width,i,False) for i in range(1,width+1)]
    cases += [(max(1,width-2),width,False),(0,1,True),(width,1,True),(width,1,False)]
    for length, accepted, invalid in cases:
        cu[1] = length
        acc[0] = accepted
        idx.copy_(original)
        if invalid:
            idx.zero_()
        x.copy_(torch.randn_like(x)*.25)
        for graph,_,_,_ in arms.values():
            graph.replay()
        ref = arms["stock"][1:]
        for mode in MODES[1:]:
            for lhs,rhs,name in zip(arms[mode][1:],ref,("out","conv","state")):
                bit_equal(lhs,rhs,f"{mode}/{name}/L={length}/A={accepted}")
        assert (ref[0][:,length:] == 0).all().item()
        if invalid:
            assert (ref[0] == 0).all().item()
    print(dict(check="state_cache_bitwise_graph",heads=heads,width=width,layout=layout,
               tile=tile,prep=prep,ok=True),flush=True)

    # Cold-layer sweep: independent states exceed L2, instead of a single
    # recurrent cache repeatedly hitting L2. Identical data/addresses per arm.
    cu[1] = width
    acc[0] = 1
    idx.copy_(original)
    bank = [(conv0.clone(),state0.clone()) for _ in range(layers)]
    selected_bytes = layers * (width+1) * heads*d*d*4
    assert selected_bytes > 40*1024**2, "increase layers to exceed A100 L2"
    graphs = {}
    for mode in MODES:
        def sweep(mode=mode):
            return [call(mode,c,s) for c,s in bank]
        graphs[mode] = capture(sweep)[0]
    samples = {m:[] for m in MODES}
    for rep in range(6):
        for mode in MODES[rep%len(MODES):]+MODES[:rep%len(MODES)]:
            graph = graphs[mode]
            for cv,st in bank:
                cv.copy_(conv0); st.copy_(state0)
            graph.replay()
            torch.cuda.synchronize()
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record();end.synchronize()
            samples[mode].append(start.elapsed_time(end)*1000/(layers*repeats))
    result = {m:statistics.median(v) for m,v in samples.items()}
    print(dict(check="cold_layer_graph_timing",heads=heads,width=width,layout=layout,
               tile=tile,prep=prep,layers=layers,logical_state_bytes=selected_bytes,
               us_per_layer=result,speedup={m:result["stock"]/v for m,v in result.items()}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads",type=int,default=12)
    p.add_argument("--width",type=int,default=5)
    p.add_argument("--layers",type=int,default=24)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--tile",type=int,choices=[4,8,16,32],default=8)
    p.add_argument("--prep",choices=["vector","serial"],default="vector")
    p.add_argument("--layouts",nargs="+",choices=["SD","DS"],default=["SD","DS"])
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert 1<=a.width<=8 and a.layers>0 and a.repeats>0
    torch.manual_seed(2027)
    with torch.inference_mode():
        for layout in a.layouts:
            case(a.heads,a.width,layout,a.tile,a.prep,a.layers,a.repeats)
    print(dict(component_gate="PASS_KDA_CACHE_HINT_BITWISE",deployment_gate="PENDING_FULL_MODEL"),flush=True)


if __name__=="__main__":
    main()
