"""One A100: actual streamed scorer, packed-key and independent certificate gates."""
import argparse
import gc
import time

import torch

from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_prefill_stream import (
    checked_top, pack_reference, stream_topk,
)
from vllm.v1.attention.ops.sm80_prefill_stream_kernels import pack, certify_keys
from vllm.v1.attention.ops.sm80_prefill_compact import (
    audit_emission, compact_status, compact_stream_topk,
)
from vllm.v1.attention.ops.sm80_prefill_compact_kernels import launch_compact


def check_packing(device):
    # Use raw bit patterns rather than decimal casts; preserve signed zeros,
    # subnormals and NaN payloads. Padding must never rank.
    raw = torch.tensor([
        0xFF800000, 0xBF800000, 0x80000001, 0x80000000,
        0, 1, 0x3F800000, 0x7F800000, 0x7FC00001,
    ], dtype=torch.int64).to(torch.int32)
    s = raw.view(torch.float32).repeat(3, 1).to(device)
    lengths = torch.tensor([9,8,4], dtype=torch.int32, device=device)
    for offset in (0, 64, 128):
        expected, flags = pack_reference(s.cpu(), lengths.cpu(), offset, 8)
        actual, bad = pack(s, lengths, offset, 8)
        assert torch.equal(actual.cpu(), expected)
        assert torch.equal(bad.cpu(), flags)
        for take in (1,4,10):
            a, ab = checked_top(actual, take)
            e, eb = checked_top(expected, take)
            assert torch.equal(a.cpu(), e)
            assert torch.equal(ab.cpu(), eb)
    # A faulty selector must not be trusted, even if returned values
    # are sorted. Test wrong cutoff, duplicated keys and wrong source.
    keys = torch.tensor([[10,9,8,7],[10,9,8,7],[10,9,8,7],[10,9,8,7]],
                        dtype=torch.int64, device=device)
    values = torch.tensor([[10,9],[9,8],[10,10],[10,9]],
                          dtype=torch.int64, device=device)
    indices = torch.tensor([[0,1],[1,2],[0,0],[1,0]],
                           dtype=torch.int64, device=device)
    assert certify_keys(keys,values,indices).tolist() == [False,True,True,True]


def check_actual(rows, width, block, repeats, direct, reuse, fused=False):
    device = torch.device("cuda")
    torch.manual_seed(2027)
    # Include nonzero and unequal starts, a short row, ragged long rows
    # and a final partial score tile.
    starts = [64 + 17*(i%3) for i in range(rows)]
    if rows >= 2:
        starts[1] = starts[0]
    lengths = [max(0,width-19*i) for i in range(rows)]
    if rows >= 3:
        lengths[-1] = min(2047,width)
    ks = torch.tensor(starts,dtype=torch.int32,device=device)
    ke = ks+torch.tensor(lengths,dtype=torch.int32,device=device)
    q = torch.randn(rows,32,128,device=device).to(torch.float8_e4m3fn)
    num_keys = width+max(starts)
    keys = torch.randn(num_keys,128,device=device).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-4,1,(num_keys,),device=device).float())
    weights = torch.randn(rows,32,device=device)
    kv = (keys,scales)
    k = 2048
    opts = dict(direct_bf16=direct,key_reuse=reuse)
    stock = score(q,kv,weights,ks,ke,width)
    observed = [0]*rows

    def observer(actual, offset, live):
        for row,n in enumerate(live.tolist()):
            if n:
                assert offset == observed[row]
                assert torch.equal(actual[row,:n].view(torch.int32),
                                   stock[row,offset:offset+n].view(torch.int32)), (
                    row,offset,n,"FP32 bits")
                observed[row] += n

    got,bad = stream_topk(score,q,kv,weights,ks,ke,width,k,block,
                          score_kwargs=opts,observer=observer)
    assert observed == lengths, "incomplete score coverage"
    compact_info = {}
    if fused:
        observed[:] = [0]*rows
        actual,flags = compact_stream_topk(score,q,kv,weights,ks,ke,width,k,block,
                                          score_kwargs=opts,observer=observer,
                                          telemetry=compact_info)
        assert observed == lengths and compact_info["audit_ok"]
        assert compact_info["fused_blocks"] > 0
        assert torch.equal(actual,got) and torch.equal(flags,bad)
        # Force a real GPU buffer overflow with cutoff zero and tiny capacity.
        live = torch.tensor(lengths,device=device,dtype=torch.int32).clamp(max=block)
        cutoff = torch.zeros(rows,device=device,dtype=torch.int64)
        bits = max(1,(width-1).bit_length())
        args = (q,kv,weights,ks,ks+live,block,0,bits,cutoff,1)
        for debug in (True,False):
            packed,counters,counts,scores = launch_compact(*args,direct_bf16=direct,audit=debug)
            overflow,corrupt,nan = compact_status(packed,counters,counts,live,0,bits,cutoff)
            assert torch.equal(overflow,live>1)
            assert not bool(corrupt.any())
            assert bool(audit_emission(stock[:,:block].contiguous(),live,0,bits,
                                       cutoff,packed,counters,nan).all())
            if debug:
                for row,n in enumerate(live.tolist()):
                    assert torch.equal(scores[row,:n].view(torch.int32),stock[row,:n].view(torch.int32))
            del packed,counters,counts,scores
        del actual,flags
    tied = []
    for row,n in enumerate(lengths):
        expected = stock[row,:n].topk(min(n,k)).values
        live = got[row,got[row]>=0].long()
        assert live.numel() == min(n,k) and live.unique().numel() == live.numel()
        assert bool((live<n).all())
        assert torch.equal(stock[row,live].sort(descending=True).values,expected)
        ambiguous = n>k and bool((stock[row,:n]>=expected[-1]).sum()>k)
        tied.append(ambiguous)
        assert bool(bad[row]) == ambiguous
    # All-zero weights force a true global boundary tie. The streaming
    # selector may return a mathematically valid alternative, but must
    # reject it for rank-local stock repair.
    weights[0].zero_()
    _,forced = stream_topk(score,q,kv,weights,ks,ke,width,k,block,
                           score_kwargs=opts)
    assert bool(forced[0]) == (lengths[0]>k)
    if fused:
        _,forced_compact = compact_stream_topk(score,q,kv,weights,ks,ke,width,k,block,score_kwargs=opts)
        assert torch.equal(forced_compact,forced)
        del forced_compact
    del stock,got,bad,forced
    # Benchmark separately: score generation only vs streamed selection.
    # The former excludes native top-k and is not a fair speedup baseline.
    def measure(fn):
        fn()
        torch.cuda.synchronize()
        gc.collect()
        before=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return ((time.perf_counter()-t)*1000/repeats,
                torch.cuda.max_memory_allocated()-before)

    dense_ms,dense_peak=measure(lambda: score(q,kv,weights,ks,ke,width,**opts))
    stream_ms,stream_peak=measure(lambda: stream_topk(
        score,q,kv,weights,ks,ke,width,k,block,score_kwargs=opts))
    compact_ms,compact_peak = (measure(lambda: compact_stream_topk(
        score,q,kv,weights,ks,ke,width,k,block,score_kwargs=opts)) if fused else (None,None))
    print(dict(rows=rows,width=width,block=block,direct_bf16=direct,
               key_reuse=reuse,cutoff_ties=sum(tied),score_only_ms=dense_ms,
               streaming_selection_ms=stream_ms,score_only_peak_bytes=dense_peak,
               streaming_peak_bytes=stream_peak,fused_ms=compact_ms,fused_peak_bytes=compact_peak,
               compact_info=compact_info,gate="PASS_FP32_AND_EXACT_SET"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,nargs="+",default=[1,2,3,8,16])
    p.add_argument("--widths",type=int,nargs="+",default=[32769,262144,1048576])
    p.add_argument("--block",type=int,choices=[8192,16384,32768,65536,131072],default=8192)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--direct-bf16",action="store_true")
    p.add_argument("--key-reuse",action="store_true")
    p.add_argument("--fused-score",action="store_true")
    a=p.parse_args()
    if a.fused_score and a.key_reuse:
        p.error("qualify fused score separately from paired key reuse")
    assert torch.cuda.get_device_capability()==(8,0)
    if min(a.rows)<1 or min(a.widths)<4*a.block or a.repeats<1:
        p.error("invalid shape: require width >= 4 blocks")
    check_packing(torch.device("cuda"))
    for width in a.widths:
        for rows in a.rows:
            check_actual(rows,width,a.block,a.repeats,a.direct_bf16,a.key_reuse,a.fused_score)


if __name__=="__main__":
    main()
