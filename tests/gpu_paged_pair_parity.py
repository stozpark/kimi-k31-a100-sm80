"""After overlay install, compare native paired dense and paged CUDA results."""
import torch as t
from vllm.v1.attention.ops.sm80_prefill_key_reuse import launch_pair, launch_paged_pair


def run(page, rows, n):
    count = (n+page-1)//page
    q = t.randint(0, 256, (rows,32,128),dtype=t.uint8)
    k = t.randint(0, 256, (count*page,128),dtype=t.uint8)
    for x in (q,k):
        x[(x & 127)==127] = 0
    w = t.randn(rows,32)
    sc = t.rand(count*page)
    ends = t.linspace(1,n,rows,dtype=t.int32)
    table = t.randperm(count,dtype=t.int32)
    raw = t.zeros(count,page*132+32,dtype=t.uint8)
    raw[table.long(),:page*128] = k.reshape(count,-1)
    raw[table.long(),page*128:page*132] = sc.view(t.uint8).reshape(count,-1)
    cache = raw[:,:page*132].view(count,page,132)
    dense = t.empty(rows,n)
    launch_pair(q,k,sc,w,t.zeros_like(ends),ends,dense)
    mask = t.arange(n)[None,:] < ends[:,None]
    if rows <= 8 and page % 64 == 0:
        import os
        from unittest.mock import patch
        from triton.testing import do_bench
        from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton
        if t.cuda.get_device_capability() != (8,0):
            raise RuntimeError("decode gate requires SM80")
        query = q.view(t.float8_e4m3fn)[None]
        for flag in ("0","1"):
            with patch.dict(os.environ, KIMI_SM80_DECODE_SINGLE_PAGE=flag, KIMI_SM80_MQA_PAIR="0"):
                def decode():
                    return fp8_paged_mqa_logits_triton(query,cache,w,ends[None],table[None],n)
                actual = decode()
                if not t.equal(dense.view(t.int32)[mask],actual.view(t.int32)[mask]):
                    raise RuntimeError(f"decode mismatch {page=} {rows=} {n=} {flag=}")
                print("decode",page,rows,n,flag,"exact live scores, ms",do_bench(decode))
    for single in ([False,True] if page%64==0 else [False]):
        def score():
            return launch_paged_pair(q,cache,w,ends,table[None,:],n,single=single)
        result = score()
        if not t.equal(dense.view(t.int32)[mask],result.view(t.int32)[mask]):
            raise RuntimeError(f"score mismatch {page=} {rows=} {n=} {single=}")
        from triton.testing import do_bench
        print(page,rows,n,single,"exact live scores, ms",do_bench(score))


if __name__ == "__main__":
    t.manual_seed(17)
    t.set_default_device("cuda")
    for args in [(640,5,4096),(640,5,32768),(640,5,1048576),(32,3,73),(96,9,195),(640,17,1289),(640,4096,4096),(640,16,1048576)]:
        run(*args)
