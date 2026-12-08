# SM80 MXFP4 MoE + KDA speculative verification fusion

## Scope

**Review update:** [DUAL_FUSION_REVIEW.md](DUAL_FUSION_REVIEW.md) supersedes the original selector and benchmark instructions below. Use the fingerprinted plan with real local expert count and shape; the raw dual-fusion profile is experimental.

Branch `optimization/sm80-fused-moe-kda` preserves the previous target branch
and normal serving branch. It is based on target commit 4fe1693a7763433934d94c73047442345605d95d
and pinned vLLM a6e87997b5ae45214ec82fc8809ea1ed859579a3.
User baseline: C1 4K, 109.36 ms TPOT, 9.14 decode tok/s. No new model speed
has been measured by the author. Both new paths are opt-in.

### MXFP4
- Directly decode the existing GPTQ-Marlin 16x64 packed weight and permuted
  E8M0 scales, not a second model copy. Support E2M1 W4A16 and BF16 output.
- First kernel fuses W13 gate/up, SiTU, BF16 rounding, optional per-32
  software MXFP8 QDQ. Second fuses W2, BF16 router multiplication,
  grouped FP32 expert reduction. One small merge kernel if multiple groups.
- C1 and speculative widths M=1..8; route validity and optional EP map
  handled in kernel. No alignment metadata needed for this direct path.
- Stock Marlin for larger M, unsupported tensor layouts, non-SiTU,
  non-MXFP4, LoRA, hooks, nonzero biases/zero points/global scales, and
  batch-invariant mode. Existing distributed prepare/finalize and TP/EP
  collectives unchanged. Only SM80. This is a bandwidth-oriented vector
  reduction candidate, not a tensor-core MegaMoE port. It can lose to Marlin.
- Stock MXFP8 QDQ now uses the same software E4M3 codec below SM89,
  avoiding native FP8 conversion in the emulation path.

### KDA
- Vector preparation fuses convolution, SiLU, BF16 rounding, Q/K L2 norm,
  scaled Q, exp(gate), sigmoid(beta) across the verify window. Three CTAs
  per head/request own disjoint Q/K/V channels and update their own history.
  A serial per-head preparation is also available for comparison.
- Tiled recurrence keeps each V slice in FP32 registers across all
  candidates, reading prepared FP32 vectors; no repeated gate/norm across
  V tiles. Output norm remains in stock model code.
- Preserve original candidate state slots. Next verification selects
  accepted-1 from the previous step; do not overwrite accepted state with
  last draft. Match conv rolling history. Validate state bounds and use
  zero outputs for invalid rows. Fallback recurrent path also guards
  true index width and upper state bounds.
- Both SD and DS conv layouts. FP32 recurrent cache; bias-free Conv4,
  D=128, supported head counts, lower-bound gate, max 8 sequences.
  Unsupported paths stay stock. No RecoverSSM or PP protocol change.

### Upstream review
- [#68613](https://github.com/vllm-project/vllm/pull/68613) is the SM90
  DeepGEMM SiTU MegaMoE candidate; not directly SM80-compatible.
- [#70131](https://github.com/vllm-project/vllm/pull/70131) and
  [#71617](https://github.com/vllm-project/vllm/pull/71617) use replay/two-slot
  state ideas. Those are not drop-in multi-node Kimi patches. This branch
  keeps the existing full candidate-slot contract, rather than changing
  allocator/scheduler and rejection semantics.
- Earlier Marlin and DSpark backports remain. No unverified architecture
  guard bypass.

## Build
```bash
git fetch origin
git switch optimization/sm80-fused-moe-kda
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-dual
bash scripts/build_sm80.sh ./vllm-dual kimi-k31-sm80:dual
```
Use a fresh checkout/image and the same image on all 3 or 4 nodes.

## Component tests (inside patched GPU environment)
```bash
python tests/gpu_sm80_dual_fusion.py --quick
# Use the real local expert matrix KxN, not guessed dimensions.
python tests/gpu_sm80_dual_fusion.py --op moe --shapes "${K}x${N}" --rows 1 5 --out reports/moe-fusion.json
python tests/gpu_sm80_dual_fusion.py --op kda --heads 6 --widths 5 --out reports/kda-fusion.json
# Or generate a combined report at once:
python tests/gpu_sm80_dual_fusion.py --shapes "${K}x${N}" --rows 1 5 --heads 6 --widths 5 --out reports/dual-fusion.json
python scripts/select_dual_fusion.py reports/dual-fusion.json --moe-shape "${K}x${N}" --heads 6 --width 5
```
K and N are the **actual local packed dimensions**: K=hidden_states.shape[1],
N=w2.shape[1]*16. For TP8 KDA use --heads 12; TP16 --heads 6. The selector
requires >=5% component speedup in every requested case. With EP use
--moe-mode ep; qdq and conv-layout may be specified when established.
Output launcher_args only for winning candidates; no winner means stock.
The default sweep has eight MoE configs; --full-sweep expands to 45.
The tests compare raw FP4 independent reference and Marlin, BF16/QDQ,
TP/EP simulated mappings, rolling KDA caches across multiple verify rounds,
invalid slots, SD/DS, and CUDA graph timings. This is synthetic parity,
not a model quality certification.

## Serving ablations (same settings on every rank)
```bash
python scripts/target_profiles.py --profile spec4-dual-fusion -- \
 --layout 4n-tp16-pp2 --rank "$RANK" --head "$HEAD" --iface "$IFACE" \
 --model "$MODEL" --draft "$DRAFT" --context 36864 --text-only --run
```
3 nodes: 3n-tp8-pp3. Keep PP NCCL unchanged. Compare these profiles:
`spec4-fused` (previous target), `spec4-fused-moe`, `spec4-fused-kda`,
`spec4-dual-fusion` (both), and `spec7-dual-fusion` only after spec4.
Use the selector's flags with `spec4-fused` to enable only measured
component winners. Explicit profiles are test candidates, not measured
winners. Startup logs must contain the respective "path selected" /
"verification selected" messages. For unsupported shapes the new path
may never activate; do not mistake fallback for a speedup.
```bash
python scripts/profile_bench.py --model "$MODEL" --label dual-tp16pp2-spec4 --spec --context 4096 --output 512
```
Use the local checkpoint path for bench tokenizer; served name is kimi-k31.
Compare actual acceptance length, median/p95 TPOT, errors, and real coding
tasks against the previous same-layout profile. Also run long contexts,
cancellation/cache reuse, repeated tool calls and greedy/reference quality.
A higher synthetic component speedup can still regress end-to-end.

## Evidence and limitations
CPU-side index algebra was independently enumerated: 1024 weight nibble
positions, 64 scale positions, 1496 rolling-window index combinations.
This is not GPU numeric validation. CUDA/NVCC and a direct GitHub checkout
were unavailable in the author's container. Full build, GPU parity and
new token/s are unverified. Do not promote either candidate merely
because source review passed; measure before deploying.
