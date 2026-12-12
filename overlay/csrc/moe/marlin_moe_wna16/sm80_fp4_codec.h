// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace marlin_sm80 {

// Same two packed BF16x2 fragments as Marlin's E2M1 dequant(false).
// Decode nibble positions (2,6) and (3,7), preserving signed zero.
// A caller's unsigned q << 8 selects the other four nibbles.
__device__ __forceinline__ void fp4_to_bf16x2(
    uint32_t q, uint32_t& even, uint32_t& odd) {
  const uint32_t selectors = ((q >> 8) & 0x77u) |
                             ((q >> 16) & 0x7700u);
  // Magnitude codes 0..7: 0, .5, 1, 1.5, 2, 3, 4, 6.
  const uint32_t lo = __byte_perm(0xc0800000u, 0xc0804000u, selectors);
  const uint32_t hi = __byte_perm(0x3f3f3f00u, 0x40404040u, selectors);
  even = __byte_perm(lo, hi, 0x6240u) | ((q << 4) & 0x80008000u);
  odd = __byte_perm(lo, hi, 0x7351u) | (q & 0x80008000u);
}

}  // namespace marlin_sm80
