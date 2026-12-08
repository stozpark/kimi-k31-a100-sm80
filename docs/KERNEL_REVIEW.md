# Kernel review and optimization audit — 2026-12-08 KST

## Scope and status
Reviewed the target branch at 9ab3873304a38f6d1874cb5bbd367d4035cf2eb1
against pinned vLLM a6e87997b5ae45214ec82fc8809ea1ed859579a3.
The user's existing C1 4K result (109.36 ms TPOT, 9.14 tok/s) predates these
changes. Do not report a new throughput until measured. Previous working
and max-decode branch refs are unchanged. This review is source-level, not
a successful CUDA compile, compute-sanitizer run or model parity check.

## Local correctness repairs
- Native KDA: guard negative and upper-out-of-range state slots before
  pointer arithmetic. Invalid rows return zero without reading/writing
  recurrent or conv state. Check 16-byte cp.async alignment and actual
  CUDA launch return status. Extend TP8/16 regression to invalid slots.
- Paged MQA: reject invalid logical request indices before block-table
  dereference, mask the valid-length region with -inf; mask invalid physical
  pages, exercise both invalid cases. Downstream selectors still must
  honor row lengths and padding.
- Fix malformed host regression source (the previous manifest regex was
  broken by string replacement). Add CPU-only AST and shell checks.

## Applied upstream changes (exact old hunks matched unless noted)
| PR | Relevance and decision |
|---|---|
| [#71489](https://github.com/vllm-project/vllm/pull/71489) | Closed unmerged; use GPU-scope release store in dense and MoE Split-K unlock. Author compiled SM80; race not reproduced locally. |
| [#69231](https://github.com/vllm-project/vllm/pull/69231) | Open; cap excessive K splits for very narrow dense Marlin GEMMs on Ampere, not routed expert GEMMs. |
| [#64636](https://github.com/vllm-project/vllm/pull/64636) | Open; backport only generic CuTe SM80 lane-0 epilogue, not Qwen shape table. Author reports Qwen A100 C1 P50 TPOT -8.3 to -8.6%; not a Kimi speed claim. |
| [#69176](https://github.com/vllm-project/vllm/pull/69176) | Open; strided long logits must bypass split radix kernel. |
| [#69177](https://github.com/vllm-project/vllm/pull/69177) | Open; draft head FP8 W8A16 for CUDA without native FP8; adapt import and keep non-CUDA path unchanged. |
| [#72428](https://github.com/vllm-project/vllm/pull/72428) | Open; structured-output think exit fix. |
| [#71657](https://github.com/vllm-project/vllm/pull/71657) | Open; duplicate tool arguments in streaming and buffered parse. |

## Reviewed but not blindly applied
- #52295: pinned MRv2 PPHandler already has separate draft broadcast, deferred
  draft receive and post_update with masked request ids; draft config PP=1.
  This old patch conflicts with the newer transport. Verify PP decode parity
  rather than reverting the working implementation.
- #72413: merged Dec 7, fixes alignment requirement introduced by #71992.
  Pinned gather_initial_states does not contain that alignment assertion or
  hint; not applicable as-is.
- #66901: NVFP4 nonzero expert bias bug, not MXFP4 SiTU baseline.
- #52532/#48032: determinism candidates; do not introduce sorting overhead
  by default for C1. Compare verification output and sampled distribution.
- #72349: promising draft QK-norm/RoPE/KV fusion for compatible Qwen3 GQA
  drafter on FlashInfer; needs exact draft class/cache/backend validation and
  dependency-aware port, not enabled by default.
- #69694/#69717: DeepGEMM/VR200 indexer overlap paths are not direct SM80
  Triton fallback patches. #72512 candidate-block masking does not benefit
  vanilla Kimi K3.1 without candidate sharing.
- #72526: A100 batch-invariant BF16 matmul fallback depends on another PR;
  not the ordinary low-M path.
- #68613: SM90 MegaMoE cannot be enabled simply on SM80.
- #62535/#62417: graph dispatch corruption reported on DeepSeek; no
  evidence of same failure on this pinned Kimi configuration. Test prefill
  bearing batches and short/ragged prompts with graph vs eager.

## Extra performance candidates
- Sparse MLA vectorized split merge: opt-in `--mla-vector-reduce`, compare
  with old merge and splits 1/2/4/8/16/32. Dimension-tiled merge increases
  CTA count from six to 24 at C1 TP16 with latent rank 512; actual latency
  improvement is unknown. Fully masked rows must yield zero and -inf LSE.
- Measured CuTe skinny GEMM on SM80: `tests/gpu_sm80_skinny.py` measures
  M=1/4/5/6/8 for ordinary decode and speculative verification. Only
  parity-passing shapes that win >=5% both hot and rotated-weight cold
  graph timings and held-out cold timing are written into the plan. Exact
  kernel/runtime fingerprints gate the plan. This is not automatic
  benchmarking on the 24/32-GPU serving job; generate once per runtime.
- `spec4-fused-w8a16` optionally requests FP8 W8A16 draft head; target
  weights unchanged. If draft cannot share the target head, confirm the
  actual quantized path in startup logs. Re-measure acceptance as well as
  verify throughput; quantizing a draft does not automatically help.
- Do not enable all experimental paths at once. Use graph, spec4, spec4-fused,
  then isolated vector reduce, skinny plan, and W8A16 variants. Keep
  best measured quality-qualified profile.

## Verification commands
```bash
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-reviewed
bash scripts/build_sm80.sh ./vllm-reviewed kimi-k31-sm80:reviewed
```
Inside the new image:
```bash
python scripts/verify_runtime.py --gpu
python tests/gpu_sm80.py --contexts 4096 32768 --rows 1 4 5 6 8
python tests/gpu_sm80_skinny.py --out reports/skinny-plan.json
# Set only if the plan has passing winners, and share it with all nodes.
export KIMI_SM80_SKINNY_PLAN="$PWD/reports/skinny-plan.json"
```
In the patched upstream test environment:
```bash
KIMI_SM80_NATIVE_KDA=1 python -m pytest -q tests/models/kimi_k3/test_kda.py -k 'native_kda_invalid_state_slots or (fused_kda_decode_correctness and native)'
python -m pytest -q tests/kernels/test_top_k_per_row.py -k strided_logits
python -m pytest -q tests/v1/worker/test_gpu_draft_lm_head.py
python -m pytest -q tests/tool_use/test_kimi_k3_tool_parser.py
python -m pytest -q tests/reasoning/test_kimi_k3_reasoning_parser.py
```
Use compute-sanitizer --tool memcheck on the isolated kernel tests before
full model testing. Review actual pass/skip counts and all ranks' errors.
Run C1 4K/512-output real coding and synthetic benchmarks, compare eager
and graph outputs, long-context, cancellation/slot reuse, and acceptance
counter deltas. No physical CUDA toolchain or remote cluster was available
to the author, and the local container cannot resolve GitHub directly.
Host-check execution on the complete repo is therefore not certified.
