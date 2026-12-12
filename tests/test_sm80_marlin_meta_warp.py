"""Host-only warp metadata and generator contracts; not CUDA execution."""
from pathlib import Path
import itertools
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
GEN=ROOT/"overlay/csrc/quantization/marlin/generate_kernels.py"


def bf16_bits(x):
    b=struct.unpack("<I",struct.pack("<f",x))[0]
    return ((b+0x7fff+((b>>16)&1))>>16)&0xffff


def stock(ids,top_k,m,weights,mul):
    limit=m*top_k
    count=sum(int(x<limit) for x in ids)
    rd=[x//top_k for x in ids]
    w=[bf16_bits(weights[x if x<limit else 0]) for x in ids] if mul else []
    return tuple(ids),tuple(rd),tuple(w),count


def warp(ids,top_k,m,weights,mul):
    limit=m*top_k
    prefix=bytearray(128)
    mask=0
    for lane,x in enumerate(ids):
        valid=x<limit
        if valid:
            mask|=1<<lane
        struct.pack_into("<i",prefix,4*lane,x)
        struct.pack_into("<i",prefix,32+4*lane,x//top_k)
        if mul:
            bits=bf16_bits(weights[x if valid else 0])
            struct.pack_into("<HH",prefix,64+4*lane,bits,bits)
    struct.pack_into("<i",prefix,96,mask.bit_count())
    # Simulate overwriting all scratch after sh_new; prefix is disjoint.
    shared=prefix+bytearray([0xab])*256
    out_ids=struct.unpack_from("<8i",shared,0)
    out_rd=struct.unpack_from("<8i",shared,32)
    out_w=tuple(struct.unpack_from("<H",shared,64+4*i)[0] for i in range(8)) if mul else ()
    count=struct.unpack_from("<i",shared,96)[0]
    return out_ids,out_rd,out_w,count


def visits(parallel,k_tiles,n_tiles,grid):
    total=parallel*n_tiles
    p2=total
    p1=0
    if total>grid:
        p2=total%grid
        if p2*3<=grid:
            p2+=grid
        p1=(total-p2)//grid
    iters=(k_tiles*p2+grid-1)//grid
    for cta in range(grid):
        ids=[(cta+i*grid)//n_tiles for i in range(p1)]
        col_par=iters*cta//k_tiles
        row=iters*cta%k_tiles
        col=(col_par+total-p2)%n_tiles
        par=(col_par+total-p2)//n_tiles
        ids.append(par)
        while True:
            steps=iters*(cta+1)-(k_tiles*col_par+row)
            if steps<=0 or col_par>=p2:
                break
            if col==n_tiles:
                col=0
                par+=1
                ids.append(par)
            col_par+=1
            col+=1
            row=0
        yield [p for p in ids if p<parallel]


class Contract(unittest.TestCase):
    def test_metadata(self):
        cases=0
        for top_k,m in [(16,m) for m in range(1,9)]+[(1,m) for m in (1,5,16,32,80,128)]:
            limit=m*top_k
            weights=[(-0.0 if i%7==0 else (i+0.5)/257) for i in range(limit)]
            for mask,mul in itertools.product(range(256),(False,True)):
                ids=[(i*13+mask)%limit if mask&(1<<i) else limit for i in range(8)]
                self.assertEqual(stock(ids,top_k,m,weights,mul),warp(ids,top_k,m,weights,mul))
                cases+=1
        self.assertEqual(cases,7168)

    def test_rejected_reuse_schedule(self):
        # Scope of the failed reuse idea: M8 MXFP4 group size 32, so
        # group_blocks=2 < thread_k_blocks and iters is not rounded.
        cases=0
        updates=0
        for parallel,k,n,grid in itertools.product(
                (1,2,4,8,16,32,64,80,128),(2,4,12,24,48,64),
                (1,2,4,8,12,24,48),(108,216,324,432)):
            for ids in visits(parallel,k,n,grid):
                self.assertTrue(all(a!=b for a,b in zip(ids,ids[1:])))
                updates+=len(ids)
            cases+=1
        self.assertEqual(cases,1512)
        self.assertGreater(updates,0)

    def test_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            dense=Path(tmp)/"marlin"
            moe=Path(tmp)/"marlin_moe_wna16"
            for p in (dense,moe):
                p.mkdir()
                subprocess.run([sys.executable,str(GEN),"8.0",str(p)],check=True)
            self.assertEqual((dense/"kernel_selector.h").read_bytes(),
                             (moe/"kernel_selector.h").read_bytes())
            self.assertEqual({p.name for p in dense.iterdir()},
                             {p.name for p in moe.iterdir()})
            count=0
            for p in dense.iterdir():
                q=moe/p.name
                stock=[x for x in p.read_text().splitlines() if x.strip()]
                actual=[x for x in q.read_text().splitlines() if x.strip()]
                eligible=[x for x in stock if "vllm::kFE8M0fnu.id()" in x
                          and ", true, 4, 2, false>( MARLIN_KERNEL_PARAMS );" in x
                          and p.name=="sm80_kernel_bfloat16_fe2m1f_bfloat16.cu"]
                expected=[x.replace(">( MARLIN_KERNEL_PARAMS );",
                                    suffix+">( MARLIN_KERNEL_PARAMS );")
                          for x in eligible
                          for suffix in (", true", ", false, true", ", false, false, true",
                                         ", false, false, false, true",
                                         ", false, false, false, false, true",
                                         ", false, false, false, false, false, 1",
                                         ", false, false, false, false, false, 2")]
                extra=[x for x in actual if x not in stock]
                self.assertCountEqual(extra,expected)
                self.assertEqual([x for x in actual if x not in extra],stock)
                if not extra:
                    self.assertEqual(p.read_bytes(),q.read_bytes())
                else:
                    self.assertEqual(len(eligible),3)
                count+=len(extra)
            self.assertEqual(count,21)


if __name__=="__main__":
    unittest.main()
