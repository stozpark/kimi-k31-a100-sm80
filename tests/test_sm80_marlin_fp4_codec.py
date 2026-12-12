"""Compile the actual direct decoder with a CPU PRMT model; no GPU claim."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADER_DIR = ROOT / "overlay/csrc/moe/marlin_moe_wna16"
CPP = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

// __byte_perm selects four bytes from two 32-bit words, low three bits
// of each selector nibble. All actual selectors in this test are 0..7.
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    const uint64_t src = uint64_t(a) | (uint64_t(b) << 32);
    uint32_t out = 0;
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned sel = (s >> (4*j)) & 15u;
        if (sel >= 8) std::abort();
        out |= uint32_t((src >> (8*sel)) & 255u) << (8*j);
    }
    return out;
}
#define __device__
#define __forceinline__ inline
#include "sm80_fp4_codec.h"

static uint16_t stock(unsigned code) {
    // Pinned stock BF16 bit extraction followed by multiply by 2^126.
    const uint16_t raw = uint16_t(((code & 8u) << 12) | ((code & 7u) << 6));
    uint32_t bits = uint32_t(raw) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    x = std::ldexp(x, 126);
    std::memcpy(&bits, &x, sizeof(bits));
    if (bits & 0xffffu) std::abort();  // exact BF16 result, no rounding
    return uint16_t(bits >> 16);
}
static uint16_t canonical(unsigned code) {
    constexpr uint16_t m[8] = {0x0000,0x3f00,0x3f80,0x3fc0,
                               0x4000,0x4040,0x4080,0x40c0};
    return m[code & 7u] | uint16_t((code & 8u) << 12);
}
static uint32_t pair(uint32_t q, unsigned a, unsigned b) {
    const unsigned x = (q >> (4*a)) & 15u;
    const unsigned y = (q >> (4*b)) & 15u;
    if (stock(x) != canonical(x) || stock(y) != canonical(y)) std::abort();
    return uint32_t(stock(x)) | (uint32_t(stock(y)) << 16);
}
static void check(uint32_t q) {
    uint32_t even, odd;
    marlin_sm80::fp4_to_bf16x2(q, even, odd);
    if (even != pair(q,2,6) || odd != pair(q,3,7)) std::abort();
    marlin_sm80::fp4_to_bf16x2(q << 8, even, odd);
    if (even != pair(q,0,4) || odd != pair(q,1,5)) std::abort();
}
int main() {
    // Each of the two consumed four-nibble groups exhausts all 2^16
    // patterns; vary unrelated bits with a bijection and then random words.
    for (uint32_t n = 0; n < 65536u; ++n) {
        const uint32_t m = n ^ 0xa59cu;
        check(((n & 255u) << 8) | ((n & 0xff00u) << 16) |
              (m & 255u) | ((m & 0xff00u) << 8));
    }
    std::mt19937 rng(20261212);
    for (int i = 0; i < 100000; ++i) check(rng());
    std::puts("PASS 165536 words; 331072 helper calls; 1324288 BF16 values");
}
'''


class Codec(unittest.TestCase):
    def test_compiled_host_model(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        self.assertIsNotNone(compiler, "C++ compiler required for direct codec host gate")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fp4_probe"
            subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra",
                            "-Werror", "-I", str(HEADER_DIR), "-x", "c++", "-",
                            "-o", str(exe)], input=CPP, text=True, check=True)
            result = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertIn("PASS 165536 words; 331072 helper calls; 1324288 BF16 values",
                          result.stdout)
            print(result.stdout.strip())

    def test_pipeline_group_dependencies(self):
        # Symbolic four-stage queue, not a CUDA memory-order proof. Every
        # consumer's stage is complete after wait_group<2>, and the two
        # youngest groups at slice end contain no real global copy.
        for length in range(1, 513):
            pending = list(range(3))
            complete = set()
            stages = {}

            def wait():
                while len(pending) > 2:
                    group = pending.pop(0)
                    complete.add(group)
                    if group < length:
                        stages[group % 4] = group

            wait()
            for tile in range(length):
                self.assertIn(tile, complete)
                self.assertEqual(stages[tile % 4], tile)
                pending.append(tile + 3)
                wait()
                if tile + 1 < length:
                    self.assertEqual(stages[(tile + 1) % 4], tile + 1)
            self.assertEqual(pending, [length + 1, length + 2])
            self.assertTrue(all(g >= length for g in pending))
            self.assertTrue(set(range(length)).issubset(complete))


if __name__ == "__main__":
    unittest.main()
