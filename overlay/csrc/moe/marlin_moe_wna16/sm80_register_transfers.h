// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace marlin_sm80 {

// Same four FP32 additions as stock, with the previous fragment in registers.
__device__ __forceinline__ void add_fp32x4(float* dst, int4 prev) {
  dst[0] += __int_as_float(prev.x);
  dst[1] += __int_as_float(prev.y);
  dst[2] += __int_as_float(prev.z);
  dst[3] += __int_as_float(prev.w);
}

// Preserve the original packed BF16 multiply, lane order, and rounding.
__device__ __forceinline__ int mul_bf16_pair(int packed, nv_bfloat162 score) {
  const uint32_t p = static_cast<uint32_t>(packed);
  const nv_bfloat162 in = __halves2bfloat162(
      __ushort_as_bfloat16(static_cast<uint16_t>(p)),
      __ushort_as_bfloat16(static_cast<uint16_t>(p >> 16)));
  const nv_bfloat162 out = __hmul2(in, score);
  return static_cast<int>(uint32_t(__bfloat16_as_ushort(out.x)) |
                          (uint32_t(__bfloat16_as_ushort(out.y)) << 16));
}

__device__ __forceinline__ int4 mul_bf16x8(int4 packed, nv_bfloat162 score) {
  return {mul_bf16_pair(packed.x, score), mul_bf16_pair(packed.y, score),
          mul_bf16_pair(packed.z, score), mul_bf16_pair(packed.w, score)};
}

}  // namespace marlin_sm80
