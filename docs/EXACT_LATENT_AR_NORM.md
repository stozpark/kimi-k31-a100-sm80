# Exact latent TP8 AR + RMSNorm qualification (2026-12-11)

Base: 35f90d4385f32f013c5eacfbd2260e6f147c7f8e (exact-marlin-prep-sm80).
The existing quality-preserving-50-sm80 prototype is selectively ported;
the native W13 epilogue and adaptive history scheduler are NOT merged.

## Why narrower than the original prototype

Pinned upstream a6e87997b5ae45214ec82fc8809ea1ed859579a3:
- vllm/ir/ops/layernorm.py: native IR casts the normalized FP32 activation
  to the weight dtype before multiplying the weight.
- vllm/kernels/vllm_c.py and csrc/layernorm_kernels.cu: vllm_c performs
  the FP32 normalization and multiply before the final BF16 cast.
- csrc/custom_collective_common.cuh: packed_reduce sums in absolute
  rank order, then rounds the collective output to BF16.

The fused kernel matches the latter one-stage custom AR plus vllm_c
contract: 8 BF16 values per thread, FP32 rank sum, explicit BF16 round,
same stock CUB BlockReduce<float,1024>, width/8 active threads per row,
FP32 weight multiplication followed by BF16 output. It does not match
the native IR rounding boundary. For z=1.00390625, w=1.5, the two
boundaries yield BF16 values 1.5 and 1.5078125. In FP32 accumulation,
[2^25,1,-2^25,0,0,0,0,0] in rank order yields 0, whereas combining
the two large terms first yields 1. Do not change the control reduction
algorithm or RMSNorm provider to manufacture parity.

## Implementation

- Preserve stock IPC registration, graph pointer registration, and
  per-CTA start/end barriers. One fused CTA per token. Full NVLink
  connectivity and identical TP8 configuration are prerequisites.
- Explicit custom 1stage only. Check flag, algorithm, extension presence
  and configured RMSNorm priority collectively at TP startup.
- In the actual latent runner, preserve the preceding FlashInfer path,
  only call fusion if the actual IR dispatch provider is vllm_c,
  and skip while torch.compiler.is_compiling(). No provider is forced.
- Narrow shapes: contiguous BF16 inputs and 1D BF16 weight, 1..8 rows,
  width 256..8192 divisible by 256. No variance-size override, batch
  invariance, inter-node custom AR or EP. C++ validates CUDA device,
  alignment and epsilon before launch. Tensor layout, provider and
  call order must remain consistent across ranks.
- New op is separate from stock schema; stock execution remains default.
  Rebuild the extension on every node; do not mix old/new images.
- No precision or checkpoint change. The intermediate BF16 AR output
  need not be materialized: per layer, for M=5, W=1536, its 15 KiB
  store + 15 KiB read and one allocation are eliminated (logical tensor
  traffic, not measured HBM traffic or peak allocation). One GPU launch
  is removed. Only M CTAs execute, so lost collective parallelism can
  outweigh launch savings. Eager IPC copy is still required.

## Matched experiment

Take the working serving command with unchanged checkpoint, draft,
sampling, precision, context and memory. In the SAME rebuilt image:

- Control: --tp-ar custom --ar-algo 1stage
- Candidate: --tp-ar custom --ar-algo 1stage --latent-ar-norm

Use the candidate only if the control's existing RMSNorm provider is
vllm_c; do not silently change its IR priority. First compare that
control against the previous working configuration if the original
control used a different allreduce policy. Do not combine unqualified
scheduling experiments. The launcher enforces C1 TP8 PP3/4, text-only
DSpark decode graph, no EP and no other listed tuning. Memory is reprofiled.

~~~sh
python scripts/host_check.py --torch-contracts
KIMI_SM80_TP_AR=custom KIMI_SM80_LATENT_AR_NORM=1 \
  VLLM_CUSTOM_ALLREDUCE_ALGO=1stage \
  torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_latent_ar_norm.py
~~~

The component harness deliberately sets vllm_c priority on both arms.
It checks eager and same-graph bitwise output, actual latent integration,
native-provider fallback, changed inputs, zero/tiny/rank-cancellation
inputs and alternating old/new collective order. Run on every TP8 node.
A passed component test does not demonstrate the production graph enters
the new path; require the selection log and trace of the op in actual
serving. Test matched 4K/32K/1M and representative coding requests,
acceptance and logits/tokens, peak memory, p50/p95 TPOT before promotion.

## Native W13 audit (not integrated)

The separate prototype publishes last split-K BF16 tiles using device-scope
release/acquire atomics and per-pair counters. No spinning on a partner
CTA is intended; neither producer/consumer visibility nor behavior across
all stripe schedules has been verified on CUDA. The code still writes
W13 scratch, reads both completed halves, and initializes counters with
cudaMemsetAsync. It cannot be described as eliminating W13 materialization
or necessarily reducing total launches. Its CUDA tanh/division/log2/exp2
and codec must be compared to the existing Triton SiTU-QDQ on saturation,
BF16 ties, per-32 scale boundaries, padding, different split-K final writers
and graph replay. Keep that branch isolated until the native C++ build and
strict bitwise gates pass; do not import it just to increase feature count.

## Evidence

CPU contract tests: 6/6 passed in author environment. Local files match
committed Git blob SHA:
- scripts/latent_ar_policy.py: da7b5b4728340b772c8202ec06eb6025d73201fd
- tests/test_latent_ar_contract.py: b55aab20367f2a450632f8de928fed2835c89a47

Tests cover launch policy, environment/defaults, BF16 boundary and
FP32 rank-order counterexamples. Full repository host suite, extension
compile, GPU IPC/CUDA graph execution and real model parity/speed remain
unverified. No new performance or full-model equivalence claim.
