"""Check stock vs scalar page-table decode. Uses the overlay JIT bodies directly."""
import os
from offline_paged_pair import kernels


def compile_decode(f):
    from triton.compiler import ASTSource, compile
    from triton.backends.compiler import GPUTarget
    types = (["*u8","*u8","*fp32","*i32","*i32","*i32","*fp32"]+
             ["i64"]*10+["i32"]*5+["constexpr"]*11+["*i32"]+["constexpr"]*2)
    signature = dict(zip(f.arg_names,types,strict=True))
    for start, direct in [(False,False),(True,True)]:
        for single in (False,True):
            params = dict(BLOCK_SIZE=640,NEXT_N=5,NUM_HEADS=32,HEAD_DIM=128,
                          BLOCK_H=32,BLOCK_D=128,BLOCK_N=64,CTX_2D=True,
                          HAS_INDICES=False,EMULATE_FP8=True,DIRECT_BF16=direct,
                          HAS_CONTEXT_START=start,SINGLE_PAGE=single)
            k=compile(ASTSource(f,signature,constexprs=params),
                      target=GPUTarget("cuda",80,32),options={"num_warps":4})
            print(start,direct,single,len(k.asm["cubin"]),k.asm["ptx"].count("mma.sync"))


def execute(mod):
    import torch as t
    t.manual_seed(123)
    total=0
    for page in (16,32,48,64,96,128,256,640):
        n=page*2+7
        for rows in (1,2,5):
            q=t.randint(0,256,(rows,32,128),dtype=t.uint8)
            k=t.randint(0,256,(3*page,128),dtype=t.uint8)
            for x in (q,k):
                x[(x&127)==127]=0
            w=t.randn(rows,32)
            lengths=t.tensor([n,0,page+1,1,page-1][:rows],dtype=t.int32)
            scales=t.rand(3*page)
            table=t.randperm(3,dtype=t.int32)
            raw=t.full((3,page*132+64),255,dtype=t.uint8)
            raw[table.long(),:page*128]=k.reshape(3,-1)
            raw[table.long(),page*128:page*132]=scales.view(t.uint8).reshape(3,-1)
            ref=t.full((rows,n),-13.)
            groups=(rows+1)//2
            splits=1 if rows==1 else 3
            mod._paired[(groups,splits)](q,k,scales,w,t.zeros_like(lengths),lengths,ref,
                4096,128,128,1,32,1,n,rows,n,len(k),splits,False)
            for single in ([False,True] if page%64==0 else [False]):
                ab=t.full_like(ref,-13.)
                mod._paged_pair[(groups,splits)](q,raw,w,lengths,table,ab,4096,128,
                    raw.stride(0),32,1,n,rows,n,splits,page,single)
                if not t.equal(ref.view(t.int32),ab.view(t.int32)):
                    raise RuntimeError(f"prefill mismatch {page=} {rows=} {single=}")
                for start in (False,True):
                    bt=t.cat([t.tensor([-1],dtype=t.int32),table]) if start else table
                    scores=t.full_like(ref,-13.)
                    mod._fp8_paged_mqa_logits_kernel[(rows,splits)](
                        q,raw,w,lengths,bt,lengths,scores,4096,128,raw.stride(0),32,1,
                        rows,1,len(bt),1,n,n,len(bt),3,splits,1,
                        page,rows,32,128,32,128,64,True,False,True,False,
                        t.tensor(page,dtype=t.int32),start,single)
                    if not t.equal(ref.view(t.int32),scores.view(t.int32)):
                        raise RuntimeError(f"decode mismatch {page=} {rows=} {single=} {start=}")
                    total+=1
    print("Exact decode cases:",total,"paired prefill cases:",total//2)


if __name__=="__main__":
    for mod in kernels():
        if os.environ.get("TRITON_INTERPRET")=="1":
            execute(mod)
        else:
            compile_decode(mod._fp8_paged_mqa_logits_kernel)
