# SM80 final performance candidate (2026-12-08)

**Dual fusion extension:** [DUAL_FUSION.md](DUAL_FUSION.md) documents the optional direct MXFP4 and speculative KDA kernels, component parity and profile selection.

**Latest source audit:** [KERNEL_REVIEW.md](KERNEL_REVIEW.md) describes the additional kernel bounds, upstream backports, CuTe and sparse-reduction candidates, and validation commands. Run `python scripts/host_check.py` before rebuilding.

## Contract
Keep the previous working branch unchanged. This branch extends the pinned
vLLM source rather than silently upgrading to the moving main.
Reported user baseline: C1, 4096 input tokens, 8/8 success,
8.44 output tok/s, median TPOT 109.36 ms (9.14 decode tok/s),
p95 TPOT 110.48 ms, median TTFT 1149 ms. This is user-provided data;
the exact local launch flags/revision were not available.

Primary target 50 tok/s (20 ms/token), stretch target 100 tok/s (10 ms/token).
The current branch is an engineering candidate, **not a measured achievement**.
A100 hardware and full checkpoint are unavailable to the authoring environment.

## Changes
- Retain original MXFP4 routed weights and Marlin. BF16 latent KV; original FP8
  indexer semantics via the SM80 software E4M3 codec.
- FULL_DECODE_ONLY graphs with explicit C1 graph capture; no synthetic rejection.
- Native fused KDA for non-speculative decode: SM80 build target, no PDL on
  Ampere, H=6 and H=12 for TP16/8, explicit FP32 recurrent cache.
- DSpark K3.1 draft with real probabilistic drafting and block rejection;
  opt-in #71753 fused sampler. No claim that non-spec KDA and DSpark speedups add.
- Pack DSA input/index key and query/index query projections into two GEMMs,
  preserve BF16 cache writes; use existing independent gate stream overlap.
- Measured-only SM80 BF16 split-K GEMV: shape-specific winners after FP32
  parity and held-out graph timing. Unmeasured shapes fall back.
- TP8 PP3, TP8 PP4, TP16 PP2; EP optional, explicit PP layer partition.
  PP stays NCCL; DCP=1. RecoverSSM cannot be used with PP>1 on pinned source.
- Latest upstream #69694/#69717 overlap/localization changes are not blindly
  cherry-picked: their DeepGEMM and die-local paths are not the SM80 fallback.
  #68731 specialized low-latency backend is not established on A100.
  #50928 is closed without merge and its remaining DP/PCP padding changes are
  not needed for this DP1/PCP1 target. No architecture-guard bypass for
  Blackwell-only kernels.

## Build and physical checks
```bash
bash scripts/prepare_upstream.sh ./vllm-target
bash scripts/build_sm80.sh ./vllm-target kimi-k31-sm80:target
```
Distribute the exact image across all allocated nodes. Use the same CUDA 13.x
environment and target/draft snapshots. Do not replace the known working
image in-place. If using a previously working source build environment,
apply this branch to a fresh checkout and rebuild C++ extensions, not a
Python-only copy. Inspect actual runtime CLI and driver compatibility.

Run from this repository inside the patched image:
```bash
python scripts/verify_runtime.py --gpu
python tests/gpu_sm80.py
python tests/gpu_sm80_gemv.py --out reports/gemv-plan.json
```
The optional GEMV plan must be generated on the same A100 model/runtime,
then made available at the same path on all participating nodes:
```bash
export KIMI_SM80_GEMV_PLAN="$PWD/reports/gemv-plan.json"
```
Unset to use normal BF16 linears. This only affects C1 and measured shapes.

From patched upstream with test dependencies:
```bash
python -m pytest -q tests/v1/attention/test_triton_mla_sparse.py -k 'not fused_q'
KIMI_SM80_NATIVE_KDA=1 python -m pytest -q tests/models/kimi_k3/test_kda.py -k 'fused_kda_decode_correctness and native'
KIMI_SM80_FUSED_MARKOV=1 python -m pytest -q tests/v1/spec_decode/test_dspark_fused_markov.py
```
Inspect passes/skips (all-skipped is not success). Run KDA speculative state
and full model parity, tool calls, long-context retrieval and real coding
workloads before deploying to users.

## Start on each participating node
The model and draft are local snapshots. Official recipe pins
Inferact/Kimi-K3.1-Pro-DSpark revision e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f.
Set RANK, HEAD, IFACE, MODEL, DRAFT for your allocation. The head API remains
loopback unless explicitly protected and rebound. Use 4n-tp16-pp2 for four
nodes or 3n-tp8-pp3 for three nodes. All ranks use the same profile/flags.
```bash
python scripts/target_profiles.py --profile spec4-fused -- \
  --layout 4n-tp16-pp2 --rank "$RANK" --head "$HEAD" --iface "$IFACE" \
  --model "$MODEL" --draft "$DRAFT" --context 36864 --text-only --run
```
This is the proposed first fast configuration, not a measured winner.
The profiles can be printed with `python scripts/target_profiles.py --list`.
If a profile fails, return to the working branch or use graph/stock profile
in this branch; do not silently discard failures. Native KDA requires no spec;
the fused sampler is used only on compatible DSpark code paths. Verify
startup logs for actual backend selection and capture success.

## Benchmark each profile on a dedicated idle instance
```bash
python scripts/profile_bench.py --model "$MODEL" --label tp16pp2-spec4-fused --spec
python scripts/rank.py --context 4096 --output 512
```
For non-spec profiles omit --spec. The probe records actual acceptance counter
deltas, not synthetic acceptance. Record one distinct label per configuration.
Start from graph (no spec), then native-packed, spec4, spec4-packed,
spec4-fused, spec3/spec5/spec7, spec7-fused and spec4-ep/spec4-fused-ep.
Repeat on both three and four nodes if available. Compare 32K and 128K with
context limit raised enough for input plus output; record real coding results.
Do not use synthetic acceptance in serving. The throughput winner is not
automatically quality-qualified. Require deterministic task correctness,
sampled distribution regression, cache isolation, tool parser, long-context
retrieval, and absence of errors before selecting a deployment profile.

The required verify-cycle budget is 1000*A/T ms for A emitted tokens per
cycle and target speed T. At A=3.46, 50 tok/s requires <=69.2 ms and
100 tok/s <=34.6 ms including draft, verification and communication.
At A=4.16 the respective budgets are 83.2/41.6 ms. These A values are
official recipe synthetic reference values, not local acceptance results.

## Remaining evidence
No physical CUDA build, full checkpoint load, accuracy comparison or target
speed measurement has been completed for this branch by the author. The
known working baseline remains separately available. The code provides
experimental paths and measurable choices; it cannot certify 50/100 tok/s.
