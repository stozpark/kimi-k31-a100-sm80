#pragma once
// SM80 experimental last-writer SiTU + MXFP8 QDQ. Both inputs are the
// already-rounded BF16 Marlin W13 outputs. No CTA spins on its partner.
#include <cuda_bf16.h>
#include <cfloat>
#include <cstdint>

namespace MARLIN_NAMESPACE_NAME {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ float situ_round_e4m3(float x) {
  const unsigned sign = __float_as_uint(x) & 0x80000000u;
  const float ax = fminf(fabsf(x), 448.f);
  const unsigned b = __float_as_uint(ax);
  unsigned normal = (b + 0x7ffffu + ((b >> 20) & 1u)) & 0x7ff00000u;
  unsigned subcode = __float_as_uint(__fadd_rn(__fmul_rn(ax,512.f),12582912.f)) - 0x4b400000u;
  unsigned sub = __float_as_uint(__fmul_rn(float(subcode),1.f/512.f));
  return __uint_as_float(sign | (isnan(x) ? 0x7fc00000u :
                         ax >= 0.015625f ? normal : sub));
}

template <int TILE_N, int THREADS>
__device__ __forceinline__ void sm80_finish_situ_pair(
    const int4* c, void* out, int* done, int block_id, int slice_col,
    int prob_n, int valid_rows, const int* sorted_ids, float beta, float linear) {
  const int n = prob_n / 2;
  const int half_tiles = n / TILE_N;
  const int tile = slice_col % half_tiles;
  // Every last split-K writer publishes its BF16 output exactly once.
  // Fence all producer threads, then one acq_rel atomic per tile pair.
  __threadfence();
  __syncthreads();
  int winner = 0;
  if (threadIdx.x == 0) {
    int old;
    int* address = done + block_id * (n / 32) + tile;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(address), "r"(1) : "memory");
    winner = (old == 1);
  }
  if (__syncthreads_or(winner)) {
    const volatile unsigned short* src =
        reinterpret_cast<const volatile unsigned short*>(c);
    auto* dst = reinterpret_cast<nv_bfloat16*>(out);
    const int lane = threadIdx.x & 31;
    constexpr int GROUPS = TILE_N / 32;
    for (int work = threadIdx.x / 32; work < valid_rows * GROUPS;
         work += THREADS / 32) {
      const int64_t row = sorted_ids[work / GROUPS];
      const int col = tile * TILE_N + (work % GROUPS) * 32 + lane;
      const float g = __bfloat162float(__ushort_as_bfloat16(src[row * prob_n + col]));
      float u = __bfloat162float(__ushort_as_bfloat16(src[row * prob_n + n + col]));
      // Keep the same tanh form and BF16 boundary as existing SiTU-QDQ.
      float a = __fmul_rn(__fmul_rn(0.5f * beta, tanhf(__fdividef(g,beta))),
                         __fadd_rn(1.f,tanhf(__fmul_rn(g,.5f))));
      if (linear > 0.f) u = __fmul_rn(linear,tanhf(__fdividef(u,linear)));
      float z = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a,u)));
      float mx = fabsf(z);
      #pragma unroll
      for (int off=16; off>0; off>>=1)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));
      mx=fmaxf(mx,FLT_MIN);
      float sb=fminf(254.f,fmaxf(0.f,ceilf(__log2f(__fdividef(mx,448.f)))+127.f));
      int b=static_cast<int>(sb);
      float scale=__uint_as_float(b>0 ? (unsigned(b)<<23) : (1u<<22));
      float q=situ_round_e4m3(__fmul_rn(z,exp2f(127.f-sb)));
      dst[row*n+col]=__float2bfloat16_rn(__fmul_rn(q,scale));
    }
  }
  // Shared route metadata may be overwritten by the next Marlin stripe.
  __syncthreads();
}
#endif
} // namespace MARLIN_NAMESPACE_NAME
