# Exact Marlin preparation fusion (SM80; 2026-12-11)

Base: 80b07e563063f3051c3bf49f7481283e0ae635a4.
This is an isolated, default-off experiment; keep the prior working image.
No new GPU performance result is claimed.

## Change and equivalence contract

The inherited Marlin lock workspace already uses per-stream persistent reuse
when a workspace manager is initialized. Do not add another shared lock pool.
The existing separate quality-preserving-50-sm80 branch contains a native
W13 final-tile SiTU/QDQ epilogue and latent AR/RMSNorm candidate. Neither is
merged into this experiment: native GPU compilation and parity are pending.

This branch combines the input MXFP8 QDQ and active-route alignment launches,
not the two Marlin GEMMs. QDQ uses the actual existing Triton JIT body,
4x512 tile, two warps, same E4M3 codec, per-32 scale, BF16 rounding and
no input mutation. The extra CTA executes the existing stable small-route
alignment body with two rather than four warps. Both branches read existing
inputs and write disjoint output buffers. No cross-CTA waits or atomics are
introduced. Same-stream W13 is enqueued after the combined kernel.

For M rows and K input channels, launch grid is
ceil(M/4) x (ceil(K/512)+1). The original QDQ CTAs retain exactly their
program IDs; one extra CTA writes alignment metadata and at most one
extra CTA is idle for M<=8. With C=M*topk<E the existing Marlin selector
chooses block M=8. Sorted route capacity remains C*8, with the same
padding and expert indices. W13/W2, router weights, intermediate SiTU/QDQ,
FP32 reduction and BF16 result use the inherited implementation.

The candidate removes one preparation launch for each eligible MoE call,
not a GEMM or an activation/weight copy. Register allocation, occupancy
and two-warp alignment can regress performance; no latency or memory
saving is guaranteed. The combined JIT must compile on A100.

## Eligibility and ablation

Use the working launch command; compare two arms in the same image:

- Control: --marlin-route-align
- Candidate: --marlin-route-align --marlin-fused-prep

The launcher requires Marlin SiTU-QDQ, C1 TP8 PP3/4 text-only speculative
decode graph, no EP/custom MoE/MMA, stock input QDQ geometry and rounding,
no competing scheduling experiment or old fusion plan. Runtime additionally
checks BF16 contiguous input, CUDA SM80, 1..8 rows and 1..16 routes,
C<E<=65536, no expert map, no hooks/LoRA, and matching local/global
expert count. Unsupported inputs keep the inherited path.

The control deliberately uses active-route alignment too, to isolate
the launch fusion. First qualify the active-route alignment against
the ordinary Marlin alignment using the inherited GPU test.

## Validation

CPU grid/index contracts: 4/4 tests passed locally, 2,048 grid shapes
(1..8 rows, 32..8192 channels in steps of 32), coverage of valid 32-value
QDQ blocks, original block selection and padded route capacity.
The executed test and committed test blob SHA match:
10826b5c9686a6a740d3671899248c09190c5c0c.
These do not execute the Triton source or validate GPU numerics.

Run in the patched runtime:

~~~sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_marlin_qdq.py --quick
python tests/gpu_sm80_marlin_prep.py --shapes 512x256 1536x256 --rows 1 5 8
~~~

Replace example shapes/expert count with actual local model values.
The new GPU test requires raw BF16 QDQ equality (including every BF16
encoding), identical alignment tensors for shared/disjoint/invalid routes,
changed values on the same CUDA graph, and bitwise full Marlin output
against the separated path. It reports isolated preparation and complete
MoE graph timings; these are not end-to-end tok/s.

Verify actual route selection in logs; then run same-image 4K/32K/1M
and real coding benchmarks with identical model/draft/precision,
context/batch/prefix and sampling settings. Compare acceptance, p50/p95
TPOT and model outputs. Keep the candidate disabled on any mismatch or
no net gain. Full host check, GPU JIT, model parity and performance remain
unverified in the author environment (no A100 or Triton).
