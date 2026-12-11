"""Single-A100 qualification of paired prefill scorer against stock FP32 bits."""
import argparse

import torch

from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_prefill_key_reuse import launch_pair


def finite_fp8(shape, device):
    # Sample all finite E4M3FN encodings, including signed zeros/subnormals.
    raw = torch.randint(0, 254, shape, dtype=torch.int16, device=device)
    raw = (raw + (raw >= 127).to(torch.int16)).to(torch.uint8)
    return raw.view(torch.float8_e4m3fn)


def inputs(starts, ends, width, num_keys, *, strided=False):
    rows = len(starts)
    device = torch.device("cuda")
    if strided:
        q = finite_fp8((rows,64,128),device)[:,::2,:]
        k = finite_fp8((num_keys*2,128),device)[::2,:]
        weights = torch.randn(rows,64,device=device)[:,::2]
        scale = torch.exp2(torch.randint(-4,3,(num_keys*2,),device=device).float())[::2]
    else:
        q = finite_fp8((rows,32,128),device)
        k = finite_fp8((num_keys,128),device)
        weights = torch.randn(rows,32,device=device)
        scale = torch.exp2(torch.randint(-4,3,(num_keys,),device=device).float())
    ks = torch.tensor(starts,dtype=torch.int32,device=device)
    ke = torch.tensor(ends,dtype=torch.int32,device=device)
    return q,k,scale,weights,ks,ke,width


def compare_defined(a,b,starts,ends,width,label):
    for row,(s,e) in enumerate(zip(starts,ends)):
        n = min(max(e-s,0),width)
        stop = min(width,((n+63)//64)*64)
        if not torch.equal(a[row,:stop].view(torch.int32),b[row,:stop].view(torch.int32)):
            raise AssertionError(f"{label}: row {row}, defined FP32 bits differ")


def check_case(starts,ends,width,num_keys,*,strided=False,direct=False):
    q,k,scale,weights,ks,ke,width = inputs(starts,ends,width,num_keys,strided=strided)
    args = (q,(k,scale),weights,ks,ke,width)
    stock = score(*args)
    candidate = score(*args,key_reuse=True,direct_bf16=direct)
    compare_defined(stock,candidate,starts,ends,width,"stock vs paired")
    if len(starts) >= 2:
        # Direct launch with a poison buffer verifies the pair kernel does not
        # write unowned tiles, not just that its valid scores are correct.
        sentinel = 0x7FC00042
        out = torch.empty_like(stock)
        out.view(torch.int32).fill_(sentinel)
        launch_pair(q.view(torch.uint8),k.view(torch.uint8),scale,weights,ks,ke,out,
                    direct_bf16=direct)
        compare_defined(stock,out,starts,ends,width,"stock vs direct launch")
        for row,(s,e) in enumerate(zip(starts,ends)):
            n = min(max(e-s,0),width)
            stop = min(width,((n+63)//64)*64)
            assert bool((out[row,stop:].view(torch.int32)==sentinel).all()), "unexpected tail store"


def benchmark(rows,width,repeats,direct):
    starts = [0]*rows
    ends = [max(0,width-rows+1+i) for i in range(rows)]
    q,k,scale,w,ks,ke,width = inputs(starts,ends,width,width)
    args = (q,(k,scale),w,ks,ke,width)
    stock = score(*args)
    candidate = score(*args,key_reuse=True,direct_bf16=direct)
    compare_defined(stock,candidate,starts,ends,width,"long score parity")
    del stock,candidate

    def timed(**kw):
        score(*args,**kw)
        torch.cuda.synchronize()
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            score(*args,**kw)
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/repeats

    base = timed()
    same_codec = timed(direct_bf16=direct)
    pair = timed(direct_bf16=direct,key_reuse=True)
    print(dict(rows=rows,width=width,direct_bf16=direct,stock_ms=base,
               same_codec_ms=same_codec,paired_ms=pair,
               paired_only_speedup=same_codec/pair,
               component_gate="PASS_FP32_BITS"),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths",type=int,nargs="+",default=[32768,262144,1048576])
    p.add_argument("--rows",type=int,nargs="+",default=[2,3,8,16])
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--direct-bf16",action="store_true")
    a = p.parse_args()
    assert torch.cuda.get_device_capability() == (8,0)
    if min(a.widths)<64 or min(a.rows)<2 or a.repeats<1:
        p.error("invalid benchmark shape")
    torch.manual_seed(2027)
    cases = [
        ([0],[64],65,65),
        ([0,0],[1,65],65,65),
        ([17,17,8],[82,147,137],133,140),
        ([-3,-3,20,21,0],[64,130,100,200,0],137,120),
        ([4,4,4],[4,4,4],129,17),
        ([0,0,0],[0,129,128],129,129),
    ]
    for args in cases:
        for strided in (False,True):
            check_case(*args,strided=strided,direct=a.direct_bf16)
    for width in a.widths:
        for rows in a.rows:
            benchmark(rows,width,a.repeats,a.direct_bf16)
    print(dict(component_gate="PASS_PAIR_ADDRESS_AND_SCORE_BITS",
               deployment_gate="PENDING_TP8_AND_REAL_MODEL"),flush=True)


if __name__ == "__main__":
    main()
