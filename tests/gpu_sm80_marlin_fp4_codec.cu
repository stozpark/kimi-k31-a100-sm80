// SPDX-License-Identifier: Apache-2.0
// Compile against the pinned vLLM csrc and the actual overlay codec header.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

#define MARLIN_NAMESPACE_NAME marlin_fp4_probe
#include "quantization/marlin/dequant.h"
#include "sm80_fp4_codec.h"

__device__ uint32_t bits(nv_bfloat162 v) {
  return uint32_t(__bfloat16_as_ushort(v.x)) |
         (uint32_t(__bfloat16_as_ushort(v.y)) << 16);
}

__device__ bool compare(uint32_t q, unsigned* errors) {
  nv_bfloat162 stock[2];
  marlin_fp4_probe::dequant<nv_bfloat162, vllm::kFE2M1f.id(), false>(
      static_cast<int>(q), stock);
  uint32_t even, odd;
  marlin_sm80::fp4_to_bf16x2(q, even, odd);
  const uint32_t s0 = bits(stock[0]), s1 = bits(stock[1]);
  if (even == s0 && odd == s1) return true;
  if (atomicAdd(errors, 1u) == 0)
    printf("q=%08x stock=%08x,%08x candidate=%08x,%08x\n",
           q, s0, s1, even, odd);
  return false;
}

__global__ void probe(unsigned* errors) {
  const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 65536u) return;
  const uint32_t m = n ^ 0xa59cu;
  const uint32_t q = ((n & 255u) << 8) | ((n & 0xff00u) << 16) |
                     (m & 255u) | ((m & 0xff00u) << 8);
  compare(q, errors);
  compare(q << 8, errors);
}

#define CHECK(expr) do { \
  cudaError_t rc = (expr); \
  if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc)); \
    return 2; \
  } \
} while (0)

int main() {
  int dev;
  cudaDeviceProp prop{};
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&prop, dev));
  if (prop.major != 8 || prop.minor != 0) {
    std::fprintf(stderr, "requires SM80\n");
    return 2;
  }
  unsigned* errors = nullptr;
  CHECK(cudaMalloc(&errors, sizeof(unsigned)));
  CHECK(cudaMemset(errors, 0, sizeof(unsigned)));
  probe<<<256, 256>>>(errors);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  unsigned count = 0;
  CHECK(cudaMemcpy(&count, errors, sizeof(count), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(errors));
  std::printf("FP4 actual stock GPU gate: %u/131072 fragment-pair mismatches\n", count);
  return count == 0 ? 0 : 1;
}
