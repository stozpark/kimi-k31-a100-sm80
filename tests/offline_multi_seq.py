"""Compare mixed TP8 owner slices to isolated request KV via Triton interpreter."""
import os
import torch as t
from offline_paged_pair import kernels


def run(m):
    t.manual_seed(42)
    width=193
    for count in range(2,9):
        k=t.randint(0,110,(count*width,128),dtype=t.uint8)
        sc=t.rand(len(k))
        req=t.arange(count).repeat_interleave(5)
        n=len(req)
        q=t.randint(0,110,(n,32,128),dtype=t.uint8)
        w=t.randn(n,32)
        starts=(req*width).int()
        lengths=t.tensor([1,64,65,129,width]*count,dtype=t.int32)
        def score(q,k,sc,w,s,e):
            out=t.full((len(q),width),-99.)
            m._paired[((len(q)+1)//2,2)](q,k,sc,w,s,e,out,4096,128,128,1,32,1,width,len(q),width,len(k),2,False)
            return out
        ref=[]
        for i in range(count):
            r=slice(i*5,i*5+5)
            b=slice(i*width,(i+1)*width)
            ref.append(score(q[r],k[b],sc[b],w[r],t.zeros_like(starts[r]),lengths[r]))
        expected=t.cat(ref)
        for size in (n,(n+7)//8):
            parts=[]
            for j in range(0,n,size):
                r=slice(j,j+size)
                parts.append(score(q[r],k,sc,w[r],starts[r],starts[r]+lengths[r]))
            if not t.equal(t.cat(parts).view(t.int32),expected.view(t.int32)):
                raise RuntimeError((count,size))
        print(count,"requests, mixed and TP8 slices match isolated scores")


if __name__=="__main__":
    if os.environ.get("TRITON_INTERPRET")!="1":
        raise RuntimeError("set TRITON_INTERPRET=1")
    for m in kernels():
        run(m)
