# Upstream review — 2026-12-06 (KST)

Pinned upstream main: [a6e87997b5ae45214ec82fc8809ea1ed859579a3](https://github.com/vllm-project/vllm/commit/a6e87997b5ae45214ec82fc8809ea1ed859579a3).
This checkout, rather than an unspecified nightly image, is the overlay input.

## Incorporated candidate
- [#68633](https://github.com/vllm-project/vllm/pull/68633), OPEN as of Dec 6, head 3470b0db1820f699960d1376223602739a0f4ac3. Author reports real A100 40GB/CUDA13 kernel tests. Implements Triton sparse MLA (BF16/FP16 latent), FP8 paged/non-paged MQA and software E4M3 conversion. Ported production common files to exact main with one decode-width conflict adapted; excluded DeepSeek-V3.2-only fused prologue. Added independent Kimi key/query/prologue software codec routing using the PR's helpers. No global capability spoofing.
- The overlay retains upstream SPDX notices. It is **experimental**: exact source/hash checks and Python syntax checks execute before overlay install. No local CUDA kernel compile, full Kimi checkpoint load or end-to-end correctness/latency validation was possible. The PR author did not validate Kimi-K3.1 packed hybrid caches.
- Baseline: explicitly set `--kv-cache-dtype bfloat16 --attention-backend TRITON_MLA_SPARSE` rather than auto (Kimi's config verifier selects fp8_ds_mla on non-Blackwell). DCP=1; no MXFP4 index cache; no DSpark before validation. Model weight MXFP4 retained. Packed BLHNC layout and sparse metadata must pass tests before serving.

## Merged on main — check ancestry against lock; don't double-apply
- [#65169](https://github.com/vllm-project/vllm/pull/65169) merged Dec 4: recover response when Kimi skips think channel, critical to coding agents.
- [#54347](https://github.com/vllm-project/vllm/pull/54347) merged Dec 5: Kimi sequence-parallel PP transport. MegaMoE-only; not a direct A100 speedup.
- [#66497](https://github.com/vllm-project/vllm/pull/66497) merged Nov 16: DeepSeek V4.1 native SM80/SM90 serving with DSpark, reference for later architecture-specific kernels, not a drop-in Kimi solution.

## Open PRs, NOT auto-applied
| PR | Decision |
|---|---|
| [#69694](https://github.com/vllm-project/vllm/pull/69694) | Strong performance candidate: same-layer indexer overlap, reported ~4.5–5.4% step reduction on VR200; requires FULL graph, NoPE, no spec. Re-evaluate once baseline parity works. |
| [#69717](https://github.com/vllm-project/vllm/pull/69717) | Related speculative overlap; inspect exact source before port. |
| [#64783](https://github.com/vllm-project/vllm/pull/64783) | Packed FP8 MLA decoder for *dense* TRITON_MLA; reference for compressed sparse MLA, not directly applicable. |
| [#71753](https://github.com/vllm-project/vllm/pull/71753) | Fused DSpark Markov sampling, draft status. Needs SM80 and sampled-distribution verification. |
| [#71752](https://github.com/vllm-project/vllm/pull/71752) | Confidence-head fusion, useful only adaptive verification; draft status. |
| [#71059](https://github.com/vllm-project/vllm/pull/71059) | Dynamic draft-width speedup mostly high batch; not first priority for C1. |
| [#72024](https://github.com/vllm-project/vllm/pull/72024) | Separate draft KV pool, rebased open PR; possible long-context memory gain. |
| [#66451](https://github.com/vllm-project/vllm/issues/66451) | DCP + replicated draft KV capacity loss. Keep DCP=1 initially. |
| [#70993](https://github.com/vllm-project/vllm/pull/70993) | A100 GQA/MHA speculative FlashInfer priority, explicitly not MLA; only relevant to compatible draft architecture. |
| [#68613](https://github.com/vllm-project/vllm/pull/68613) | SiTU MegaMoE SM90 only; do not use on SM80. |
| [#69318](https://github.com/vllm-project/vllm/pull/69318) | Humming int4 group-128 dense weights; not evidence for MXFP4 latent-expert MoE. |

## Required execution gates
1. Build exact upstream in CUDA 13 environment, verify wheel arch and kernel extensions on physical A100.
2. Run upstream Triton sparse MLA/indexer unit tests, add Kimi packed-cache and FP8 byte parity. Test actual 64-token page layout, strided blocks, ragged next_n, causal masks, ties and invalid indices, BF16 MLA rank 512 and actual NoPE geometry. No changes to cache dtype via monkey patch.
3. Check MXFP4 routed expert dispatch with SiTU; Marlin support is not established merely by SM80 support. Verify sample routed layers against FP32 reference. Validate KDA/recurrent-state parity, attnres, model loader, PP and TP divisibility.
4. Run deterministic and sampled coding, long context, tool calling on C1 before ranking speed. Then graph, TP16 PP2, draft tokens 3/4/5/7, overlap and fused MoE/draft paths. Log actual acceptance length and full step latency; never claim speedup from unrelated hardware.

## Additional implemented changes
- #50021 (open): backported NVIDIA KDA accepted-token bounds, causal-conv
  history bounds (rebased PDL naming), and Mamba state-copy bounds only.
  Other model/ROCm paths were deliberately excluded. GPU regression pending.
- #65059 (merged): SM80 router PDL graph overhead fix is inherited from main.
- #69717: die-local VR200 optimization is not an A100 feature. Its separate
  overlap extension is a candidate only.
- Bounded SM80 tuning: MQA CTA multiplier 2/4/6/8/12/16 and sparse MLA split
  count 0/1/2/4/8/16/32. Invalid physical page scores are masked to -inf.
  Default policy preserves the PR heuristics. Do not infer whole-model speed
  gains from synthetic kernel timings.
- Exact source overlay build/runtime verification and Kimi-specific kernel
  parity sweep are now provided; neither has passed a physical A100 run yet.
