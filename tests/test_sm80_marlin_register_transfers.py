"""Compile actual register helpers against a CPU intrinsic model (not CUDA)."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "overlay/csrc/moe/marlin_moe_wna16"
CPP = r'''
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>

struct int4 { int x,y,z,w; };
struct nv_bfloat162 { uint16_t x,y; };
static_assert(sizeof(int4) == 16 && sizeof(nv_bfloat162) == 4);

template<class To, class From> To bitcast(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To y; std::memcpy(&y, &x, sizeof(y)); return y;
}
static float __int_as_float(int x) { return bitcast<float>(x); }
static uint16_t __ushort_as_bfloat16(uint16_t x) { return x; }
static uint16_t __bfloat16_as_ushort(uint16_t x) { return x; }
static nv_bfloat162 __halves2bfloat162(uint16_t a,uint16_t b) { return {a,b}; }
static float bf(uint16_t x) { return bitcast<float>(uint32_t(x) << 16); }
static uint16_t round_bf(float x) {
    uint32_t u = bitcast<uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static nv_bfloat162 __hmul2(nv_bfloat162 a,nv_bfloat162 b) {
    return {round_bf(bf(a.x)*bf(b.x)),round_bf(bf(a.y)*bf(b.y))};
}
#define __device__
#define __forceinline__ inline
#include "sm80_register_transfers.h"

static int word(uint16_t a,uint16_t b) {
    return bitcast<int>(uint32_t(a) | (uint32_t(b)<<16));
}
static float finite_bits(uint32_t x) {
    if ((x & 0x7f800000u) == 0x7f800000u) x ^= 0x00800000u;
    return bitcast<float>(x);
}
static void reduce_case(std::array<float,4> a, std::array<float,4> b) {
    int4 prev; std::memcpy(&prev,b.data(),16);
    std::array<float,4> ref=a,got=a,scratch;
    std::memcpy(scratch.data(),&prev,16);
    for(int f=0;f<4;++f) ref[f] += scratch[f];
    marlin_sm80::add_fp32x4(got.data(),prev);
    if(std::memcmp(ref.data(),got.data(),16)!=0) std::abort();
}
static void router_case(int4 x,nv_bfloat162 w) {
    std::array<nv_bfloat162,4> scratch;
    std::memcpy(scratch.data(),&x,16);
    for(auto& p:scratch) p=__hmul2(p,w);
    int4 ref; std::memcpy(&ref,scratch.data(),16);
    int4 got=marlin_sm80::mul_bf16x8(x,w);
    if(std::memcmp(&ref,&got,16)!=0) std::abort();
}
int main() {
    std::mt19937 rng(20261212);
    for(int i=0;i<100000;++i) {
        std::array<float,4> a,b;
        for(int j=0;j<4;++j) { a[j]=finite_bits(rng()); b[j]=finite_bits(rng()); }
        reduce_case(a,b);
    }
    reduce_case({0.f,-0.f,1.f,-1.f},{-0.f,-0.f,-1.f,1.f});
    constexpr uint16_t scores[]={0,0x8000,1,0x0080,0x3b80,0x3f00,0x3f80,0x4000,0xbf80,0x7f7f};
    for(uint32_t i=0;i<65536;++i) {
        const uint16_t a=i,b=i^0xa59c,c=i^0xffff,d=i^0x1234;
        int4 x={word(a,b),word(c,d),word(b,c),word(d,a)};
        for(auto w:scores) router_case(x,{w,w});
    }
    std::puts("PASS 100001 FP32 fragment cases; 655360 BF16 packed cases");
}
'''


class RegisterTransfers(unittest.TestCase):
    def test_compiled_host_model(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        self.assertIsNotNone(compiler, "C++ compiler required for register-transfer gate")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra",
                            "-Werror", "-fno-fast-math", "-ffp-contract=off",
                            "-I", str(HEADER), "-x", "c++", "-", "-o", str(exe)],
                           input=CPP, text=True, check=True)
            r = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertIn("PASS 100001 FP32 fragment cases; 655360 BF16 packed cases", r.stdout)
            print(r.stdout.strip())

    def test_fragment_and_scratch_ownership(self):
        # Stock M8 global reduction uses only even int4 fragments (k=0,2,4,6).
        # Scratch slot is indexed by the SAME thread that loaded C_tmp.
        for tk, tn, threads in ((128,128,256),(64,128,128),(128,64,128)):
            active = 32*(tn//64)
            entries = [(active*k+t,t,k) for t in range(active) for k in range(0,8,2)]
            self.assertEqual(len({x[0] for x in entries}), 4*active)
            self.assertTrue(all(0<=a<(16*tn//4) for a,_,_ in entries))
            # Actual epilogue stride and all potential valid row counts.
            # Each int4 reader owns a disjoint eight-BF16 region.
            cols = tn//8
            stride = cols+1
            rows_per_iter = threads//cols
            # Every scalar read by a valid consumer was overwritten by
            # write_result's producer, so removed reduction scratch stores
            # cannot supply part of the final BF16 tile.
            produced = []
            for t in range(active):
                base = 8*stride*((t%32)%4*2)+(t%32)//4+64*(t//32)
                for j in range(4):
                    wr = base+16*j
                    produced.extend((wr,wr+8*stride,wr+8,wr+8+8*stride))
            expected = {r*8*stride+c for r in range(8) for c in range(tn)}
            self.assertEqual(len(produced),len(expected))
            self.assertEqual(set(produced),expected)
            for valid in range(9):
                owned = []
                for t in range(threads):
                    row,col = divmod(t,cols)
                    for _ in range((16+rows_per_iter-1)//rows_per_iter):
                        if row<valid:
                            owned.append(row*stride+col)
                            row += rows_per_iter
                self.assertEqual(len(owned),valid*cols)
                self.assertEqual(len(set(owned)),len(owned))
                self.assertEqual(set(owned),{r*stride+c for r in range(valid) for c in range(cols)})
                self.assertTrue({8*p+i for p in owned for i in range(8)} <= expected)

    def test_forced_split_k_geometry(self):
        # Mirrors the explicit GPU test: one aligned M8 block, a fixed
        # grid of one CTA/SM, K=1024 and N=256. No DP tiles; each slice
        # has one K tile per participating CTA and visits all split ranks.
        for sms in (32,42,56,108):
            for tk,tn in ((128,128),(64,128),(128,64)):
                kt,nt=1024//tk,256//tn
                self.assertLessEqual(kt*nt,sms)
                iters=(kt*nt+sms-1)//sms
                self.assertEqual(iters,1)
                self.assertGreater(kt,1)
                for col in range(nt):
                    visits=[kt-1-(cta-col*kt) for cta in range(col*kt,(col+1)*kt)]
                    self.assertEqual(sorted(visits),list(range(kt)))


if __name__ == "__main__":
    unittest.main()
