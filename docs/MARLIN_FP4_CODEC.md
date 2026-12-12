# SM80 Marlin direct FP4 to BF16 codec

Status: SOURCE_IMPLEMENTED / HOST_CPP_PRMT_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.
Base ee5ab936e1f5fd994aa152f6ad8373757d2c8c53.

## Exact operation boundary

The pinned upstream Marlin dequant.h (blob
825a5710379697e8bd18271593f237b58238fd7a) uses the E2M1 BF16
dequant(false) path for MXFP4/E8M0: extract sign and magnitude bits,
then multiply each packed BF16 pair by 2^126. In exact arithmetic
its eight positive magnitude outputs have BF16 bit patterns
0000, 3f00, 3f80, 3fc0, 4000, 4040, 4080, 40c0.
The new codec permutes integer bytes to construct those same bits,
including both signed zeros and the original reversed fragment
ordering. It uses four byte permutes per four weights and keeps
unsigned shifts. The grouped E8M0 scale decode and BF16 scale
multiplication remain separate and unchanged. No fusion of the bias
factor into the scale, no altered rounding/scale rule, no weight
repacking, no MMA, FP32 accumulation or Split-K change.

For each packed 32-bit word, two calls to the original dequant
helper contain four BF16x2 exponent-bias multiplications. This
candidate removes those source-level operations and adds integer
byte permutes. This is not a count of SASS instructions, arithmetic
throughput or a speed prediction. PRMT issue rate, compiler
scheduling and register pressure can make it slower. In particular
FP4 magnitude 0.5 goes through a BF16 subnormal in stock; host
arithmetic is not proof of the actual SM80 intrinsic's behavior.
The device gate is mandatory and must reject even signed-zero or
subnormal differences. Existing Marlin E8M0 extreme-value behavior
is not fixed by this change; official-runtime parity is unqualified.

## Pipeline synchronization audit

Retain the stock four-stage cp.async commit/wait and CTA barrier
sequence. The wait is per-thread, and a consumer may read A/B/scale
data produced by another warp. Replacing the CTA barrier by a warp
barrier or a single-thread wait is not established safe. Shared
reduction and epilogue scratch also alias the B pipeline. A symbolic
queue model for 512 slice lengths shows that after the final
wait_group<2> all real K tiles have completed and the two youngest
groups at the tail contain no real copies. This is not a device
memory-order proof. Removing the final drain of empty groups is
not implemented: empty groups are cheap and no measured gain is
available. Keep the pipeline intact until traces justify work.

## Implementation and actual host evidence

Independent --marlin-fp4-codec; three M8 BF16/MXFP4 MoE
specializations, unchanged stock selector, geometry and grid.
Default-off; disallow mixed experiments; use the existing strict
resource/occupancy gate and require mode. The old template source
is reconstructed byte-for-byte by removing the new include,
constexpr parameter, guard, decode branch and unsigned-shift branch.
No dense specialization added by design.

Actually ran tests/test_sm80_marlin_fp4_codec.py locally with g++:
2/2 unittest groups passed. The actual helper header was compiled
with a CPU PRMT model, compared against independent E2M1 bit table
and the pinned bit-extract/power-of-two multiply formula. Exhaustive
2^16 patterns in each consumed four-nibble group plus 100,000 random
packed words: 165,536 words, 331,072 helper calls and 1,324,288 BF16
values; zero mismatches. The separate symbolic pipeline model passed
lengths 1..512. The source-matched blobs are
0e69e7b7c58dfc9ee4ae5d7efcbf54e94c72e0bc (header) and
2508d61563e32dd6abb78a831bc6dadfb3c2350c (test).
These are CPU tests, not compiled CUDA or model execution.
Executed the exact source-matched generator regression suite locally:
3/3 unittest groups passed, including 15 independent extra instantiations
(three per candidate), unchanged dense output and stock selectors,
7,168 modeled metadata and 1,512 DP/Split-K schedule cases. The local
files matched Git blobs caef2aa53c20cec9b499d8de622ec4ea3342bc3b
(generator) and e1bf597185df5dd83d91fe44e5354c950b9d5415 (test).
Full launcher integration suite was not executed. No CUDA compiler or A100
available; direct clone failed DNS. Host test requires C++17.

## Qualification (not executed here)

First qualify fresh integrated all-off against unchanged venv5.
Run host checks and the actual SM80 stock-codec probe against the
pinned upstream source checkout and matching torch/CUDA toolchain:

```sh
python scripts/host_check.py --torch-contracts
test "$(git -C "$SRC" rev-parse HEAD)" = a6e87997b5ae45214ec82fc8809ea1ed859579a3
test "$(git hash-object "$SRC/csrc/quantization/marlin/dequant.h")" = 825a5710379697e8bd18271593f237b58238fd7a
TORCH_INCLUDE=$(python -c 'from torch.utils.cpp_extension import include_paths; print(include_paths()[0])')
nvcc -std=c++17 -arch=sm_80 -O3 -I"$SRC/csrc" -I"$TORCH_INCLUDE" \
  -Ioverlay/csrc/moe/marlin_moe_wna16 tests/gpu_sm80_marlin_fp4_codec.cu \
  -o /tmp/marlin_fp4_codec_probe
/tmp/marlin_fp4_codec_probe
python tests/gpu_sm80_marlin_meta_warp.py --candidate fp4-codec \
  --shapes 128x128 256x128 512x256 1536x256 7168x512 --rows 1 5 8
```

The standalone probe includes actual pinned dequant.h and the
candidate header; it checks 131,072 packed fragment-pair comparisons
on SM80. Match the serving build compiler flags too. Require
bitwise W13, SiTU-QDQ, W2, MoE and graph replay, lock reset and
compute-sanitizer checks with actual local dimensions and experts.
Inspect compiled SASS, registers, spills and occupancy; never relax
the existing gate to force a result. Benchmark independent
--marlin-fp4-codec versus the matched stock image/control with
identical startup-plan/graph-memory estimation, and against unchanged
venv5. Require model parity, acceptance, 4K/32K/1M capacity and
paired TTFT/TPOT performance before promotion. No speed claim.
