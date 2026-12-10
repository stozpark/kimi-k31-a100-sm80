"""Single-A100 qualification of fused context merge, without model weights.

Simulates eight rank-local score shards on one GPU. Run this before the TP8
component test. Synthetic success does not authorize full-model deployment.
"""
import argparse
import torch

from vllm.v1.attention.ops import sm80_context_merge as ref
from vllm.v1.attention.ops import sm80_context_merge_fused as fused

K, WORLD = 2048, 8


def equal(a, b, label):
    if not torch.equal(a, b):
        raise AssertionError(label)


def inputs(scores, ends):
    width = scores.shape[1] // WORLD
    shards = [scores[:, r*width:(r+1)*width].contiguous() for r in range(WORLD)]
    ids = [s.masked_fill(~ref.live_mask(s, ends, r*width), float('-inf'))
           .topk(K, dim=1, sorted=False).indices.to(torch.int32)
           for r, s in enumerate(shards)]
    return width, shards, ids


def run(scores, ends, impl):
    width, shards, ids = inputs(scores, ends)
    packets = torch.cat([impl.pack_indices(s, ends, r*width, ids[r])
                         for r,s in enumerate(shards)])
    selected, pivot, bad = impl.merge_packets(packets, ends, WORLD, K)
    counts = torch.cat([impl.local_certificate(s, ends, r*width, pivot, selected, bad)
                        for r,s in enumerate(shards)])
    return selected, impl.needs_stock(counts, ends, WORLD, K, bad)


def check_contract(scores, ends, actual, label, expected_fallback):
    selected, flag = actual
    if bool(flag) != expected_fallback:
        raise AssertionError(f"{label}: unexpected fallback={bool(flag)}")
    if not expected_fallback:
        # Independent full-score oracle, including complete short rows.
        for r, end in enumerate(ends.tolist()):
            if end <= K:
                target = torch.arange(end, device=scores.device, dtype=torch.int32)
            else:
                v = scores[r,:end]
                target = v.topk(K, sorted=False).indices.to(torch.int32).sort().values
                cutoff = v[target.to(torch.int64)].min()
                assert int((v >= cutoff).sum()) == K
            ids = selected[r]
            equal(ids[ids >= 0].sort().values, target, label + ": exact set")
            assert int((ids < 0).sum()) == K - target.numel()
    print(dict(check=label, fallback=bool(flag), ok=True), flush=True)


def check_kernels(scores, ends):
    width, shards, ids = inputs(scores, ends)
    packets = []
    for r,s in enumerate(shards):
        a = ref.pack_indices(s, ends, r*width, ids[r])
        b = fused.pack_indices(s, ends, r*width, ids[r])
        equal(a,b,"pack bits")
        packets.append(b)
    selected,pivot,bad = fused.merge_packets(torch.cat(packets),ends,WORLD,K)
    counts = []
    for r,s in enumerate(shards):
        a = ref.local_certificate(s, ends, r*width, pivot, selected, bad)
        b = fused.local_certificate(s, ends, r*width, pivot, selected, bad)
        equal(a,b,"certificate integers")
        counts.append(b)
    c = torch.cat(counts)
    equal(ref.needs_stock(c,ends,WORLD,K,bad),fused.needs_stock(c,ends,WORLD,K,bad),"consensus")
    for col in (3,4,5):
        corrupt = c.clone()
        # Corrupt a long row on the last simulated rank.
        corrupt[-1,col] ^= 1
        assert bool(fused.needs_stock(corrupt,ends,WORLD,K,bad))
    print(dict(check="fused_primitive_parity", ok=True), flush=True)


def check_ieee_bits(device):
    # Verify the GPU integer ordering and raw-bit pack explicitly on
    # subnormals, signed zeros, infinities and NaNs, independent of torch's
    # floating comparison behavior on the GPU.
    raw = torch.tensor([0,0x80000000,1,0x80000001,0x007FFFFF,0x807FFFFF,
                        0x00800000,0x80800000,0x7F800000,0xFF800000,
                        0x7F800001,0xFFC00000],dtype=torch.int64,device=device)
    width = K
    scores = raw.repeat((width+raw.numel()-1)//raw.numel())[:width].to(torch.int32).view(torch.float32)[None,:].contiguous()
    ends = torch.tensor([width],device=device,dtype=torch.int32)
    idx = torch.full((1,K),-1,device=device,dtype=torch.int32)
    pack = fused.pack_indices(scores,ends,0,idx)
    equal(pack[0,:,1],scores.view(torch.int32)[0],"IEEE raw score bits")
    sel = torch.arange(K,device=device,dtype=torch.int32)[None,:]
    bad = torch.zeros(1,device=device,dtype=torch.bool)
    pivot = torch.zeros(1,device=device,dtype=torch.float32)
    actual = fused.local_certificate(scores,ends,0,pivot,sel,bad)
    # CPU uses full IEEE numeric comparisons; check the GPU integer scan.
    expected = ref.local_certificate(scores.cpu(),ends.cpu(),0,pivot.cpu(),sel.cpu(),bad.cpu())
    equal(actual.cpu(),expected,"IEEE certificate")
    print(dict(check="IEEE_raw_bits_and_scan",ok=True),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width",type=int,default=131072)
    args = parser.parse_args()
    assert args.width > K and torch.cuda.get_device_capability() == (8,0)
    device = torch.device("cuda")
    width = args.width
    n = WORLD*width
    scores = torch.arange(n,device=device,dtype=torch.float32).repeat(5,1)
    ends = torch.tensor([0,K,width-1,width+17,n],device=device,dtype=torch.int32)
    check_ieee_bits(device)
    check_kernels(scores,ends)
    check_contract(scores,ends,run(scores,ends,fused),"eager_unique",False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(scores,ends,fused)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output = run(scores,ends,fused)
    graph.replay()
    check_contract(scores,ends,output,"graph_unique",False)

    original = ends.clone()
    ends.copy_(torch.tensor([1,K-1,K+1,width+1,n-13],device=device,dtype=torch.int32))
    graph.replay()
    check_contract(scores,ends,output,"graph_dynamic_lengths",False)

    # Same graph, now a genuine cutoff tie spanning all eight shards.
    scores[-1].zero_()
    graph.replay()
    check_contract(scores,ends,output,"graph_cross_shard_tie",True)

    scores[-1].copy_(torch.arange(n,device=device,dtype=torch.float32))
    ends.copy_(original)
    graph.replay()
    check_contract(scores,ends,output,"graph_restored_unique",False)

    scores[-1,0] = float('nan')
    graph.replay()
    check_contract(scores,ends,output,"graph_live_nan",True)
    print(dict(component_gate="PASS_FUSED_PRIMITIVES",deployment_gate="PENDING_TP8_AND_FULL_MODEL"),flush=True)


if __name__ == "__main__":
    main()
