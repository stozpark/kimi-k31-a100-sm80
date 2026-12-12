# Prefill regression: real window geometry and existing local pair (2026-12-12)

Base f092432dc0669a616ead212d751c1e4031e88ac1. Status: SOURCE_IMPLEMENTED / CPU_CONTRACT_PASS /
GPU_UNQUALIFIED / DEFAULT_OFF. No new serving experiment flag, no
stable image change. Follow EVIDENCE_FIRST.md rather than adding more
unprofiled micro-kernel variants.

## A concrete coverage gap

The reported guarded-rows + key-reuse real-model TTFT remains failed
at 75,481 and 150,953 actual tokens, and unproven at 978,841 tokens.
The optional long-context-only policy permits only 16..128 rows and
width 262144..1048576. The previous small fixed component shapes do
not establish the actual window distribution.

The pinned backend's dense_logits_rows returns
max(1, max_logits_bytes // (4 * max(1, max_seqlen_k))).
Pinned envs.py defaults VLLM_SPARSE_INDEXER_MAX_LOGITS_MB to 512,
and Kimi's normal indexer cache uses compression ratio 1.
The one-request chunk planner splits query rows at this cap.
Model the C1 prefill sequence with batch_tokens=4096, empty prefix,
full scheduled chunks except the final remainder, 512 MiB budget,
no fused MQA/Top-K. This is a conditional scenario, NOT recovered
scheduler logs or an actual run.

| Actual tokens | Final dense row cap | Modeled windows | Guarded long-only eligible live pairs | Local pair eligible live pairs |
| --- | ---: | ---: | ---: | ---: |
| 75481 | 1778 | 31 | 0% | 0% |
| 150953 | 889 | 105 | 0% | 0% |
| 978841 | 137 | 3716 | 1.0094% | 93.0497% |
| 1048576 | 128 | 4253 | 2.6145% | 93.9434% |

At width 978841 the last modeled scheduler chunk contains 29 windows
of 137 rows and one of 20. The full windows miss the old 128-row
guard. At 1M exactly the final full windows fit, but earlier widths
mostly have larger row caps. Eligibility fraction counts live
causal score pairs, not wall time, observed dispatch or speedup.
The full 1M row is a capacity scenario, not a request with room for
additional output tokens. The coverage mismatch could help explain
lack of long-context gain IF long-context-only was actually enabled
and the assumed budget/schedule matched. It cannot explain the short
regression if those windows were really bypassed. Exact original
flags, scheduler and raw logs remain unavailable. Do not widen the
guard on the basis of this calculation.

Run with actual budget and batch settings:
```sh
python scripts/prefill_window_budget.py --batch-tokens 4096 --budget-mib 512
```
Collect the existing window profile in a separate real-model
diagnostic to check measured coverage. The modeled fractions are
computed using the actual existing predicate formulas, verified
against the source. Rank-local pair retains its original long-width
eligibility and is still unqualified.

## Remove redundant metadata launches in existing local-pair path

Source proof: ordinary build_prefill_chunk_metadata initializes
cu_seq_lens[0]=0, aliases local_cu_seq_lens to it if unsharded,
and writes the same request-level row_start to every query's
cu_seqlen_ks. When num_reqs==1, no PCP plan, and DCP=1, starts are
zero including sub-chunks and non-contiguous query positions.
The new metadata field starts_at_zero defaults False for other
constructors; the ordinary builder sets it under these exact
conditions. The existing caller already requires a single request,
no PCP/DCP/ShardQ/deinterleave/candidate blocks and eligible SM80
pure prefill. Pass that builder proof to run_local_pair.

For explicit zero-start metadata the relative selector ends are ke,
and ks is the native zero row-start tensor. In pinned
vllm/model_executor/layers/indexer_topk.py, auto/persistent/per_row
all resolve to per_row in prefill regardless of None vs explicit
starts. The explicit flashinfer_gvr2 backend is excluded by the
existing local-pair guard. The pinned C++ top_k_per_row_prefill
takes const int* rowStarts/rowEnds, reads the same integer values,
and uses the same kernel geometry. No changed score arithmetic,
Top-K domain, tie rule, selector, output or precision. Keep the
original paired scorer as is (width and splits already runtime
arguments); no new JIT specialization. Do not infer actual speed
from fewer source-level metadata operations.

Active local pair now reuses ks and ke directly. Eliminate the
caller ke-ks and duplicate local-pair ke-ks, plus the native Python
selector zeros_like(row_ends) allocation/fill, on this proven
successful path. No device-to-host proof check in active. Shadow
collects metadata as before, verifies all starts really are zero,
compares candidate score bits and selected sets, and calls the
unchanged stock reference with None and original relative ends
before returning only stock indices. False proof fails shadow.
Default no-proof callers retain the nonzero-start behavior.
For a bypass or all-off path the original relative ends calculation
is still executed; the caller moves it below the successful
local-pair early continue. No change to existing sharded scorer,
certificate or fallback; no new flag or activation by default.

## Fair component measurement and cold-growth diagnosis

The old TP8 component timing charged stock for a new filled ID
buffer every call while candidate used a caller-owned buffer.
It also precomputed stock relative ends outside the timed call.
Repair that confound: both timed paths use the same preallocated
output and stock includes the ordinary relative-end construction.
Bypass writes into that buffer directly. Skip certificate warmup in
local-pair-only runs, skip candidate scorer check for bypass shapes,
and add --zero-start to exercise the actual C1 metadata route.
Do not overwrite the historical reported timings with results
from this changed harness.

Strict component checks on one node before any model startup:
```sh
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 20 137 --widths 978841 --shadow --selective --key-reuse --local-pair --zero-start
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 128 --widths 1048576 --shadow --selective --key-reuse --local-pair --zero-start
```
Keep original generic nonzero-start tests too. Repeat tie stress
separately; stock A/A tied-set mismatch remains a blocker, not pass.
The new zero-start shadow still uses strict selected-set and FP32
score checks. Full-model downstream MLA/KDA/cache/quality remain
mandatory; equal sets alone do not certify floating-point order.

New tests/gpu_sm80_prefill_growth.py runs each arm in a separate
process with real runtime functions and synthetic first/last
budget-shaped windows at the reported lengths, no checkpoint.
No pre-warm scorer/certificate before the first call. Reports
per-rank wall time, max-rank latency, first vs warm repeat and
actual route/rejected/recomputed rows. Uses identical inputs and
preallocated output buffers. First-call differences include
allocator/initialization and any JIT, and later shapes may reuse
compiled kernels. Not a JIT-only time or model TTFT.

Use a fresh independent Triton cache per arm (do not delete the
working serving cache), same image, exclusive node, identical
driver/settings, and separate traces:
```sh
for arm in stock guarded-pair guarded-pair-dynamic local-pair; do
  cache=$(mktemp -d)
  TRITON_CACHE_DIR="$cache" torchrun --standalone --nproc-per-node=8 \
    tests/gpu_sm80_prefill_growth.py --arm "$arm" --label "$arm" \
    --widths 32768 75481 150953 262144 524288 978841 1048576 \
    --batch-tokens 4096 --budget-mib 512 > "growth-$arm.log" 2>&1
done
```
The optional long-context-only flag must be used for guarded arms
when reproducing that exact tested configuration. The compact
certificate arm is also available but do not combine candidates.
For a separate Nsight diagnostic add --trace to expose existing
phase ranges (stock metadata/score/topk, owner score/topk,
certificate, allgather, flag plan and repair). The script is timing
diagnostic only, no parity gate; do not deploy on its output.
Real traces and actual TTFT are still needed, and this synthetic
probe omits cache gather, MoE, KDA, model/PP scheduling.

## Actual verification

Executed local Python/PyTorch CPU tests (mock native selector/scorer
and CUDA capture state):
- test_sm80_prefill_zero_start.py: 6/6 groups, direct metadata
  pointer identity, no active subtraction/tolist/collective,
  generic nonzero starts, shadow stock output, false proof and
  score mismatch rejection, short/backend/scope bypass.
- test_sm80_prefill_local_pair.py: existing 8/8 regression groups.
- test_prefill_window_budget.py: 3/3 groups, 100 randomized exact
  causal coverage cases, reported lengths, budget/policy boundaries.
The new growth harness was syntax-compiled only. Source checks
confirmed builder zero initialization/local alias, metadata field
condition, caller proof wiring and removal of the early subtraction,
actual dense-budget and both eligibility predicates. Source-matched
executed blobs:
- sm80_prefill_local_pair.py 3547d3ea2ef23652452fe32ebf11d47944d3afc8
- test_sm80_prefill_zero_start.py ff005c4c093599f6c99e676f735c5b0445b562b6
- test_sm80_prefill_local_pair.py 0d17cd0c3293864740d96818e83465e7668a49c4
- prefill_window_budget.py 9c9d01231d5c8d3e2b19d236c3e5a3ebc4ad894e
- test_prefill_window_budget.py 6867ffe9b0703fb8f51771e265f9a4929c6ab789
- syntax-only growth probe c539dc77f64d412b4e13d1a1101bbd0b227572a5

CUDA, complete runtime metadata builder/caller integration, full
host suite, actual coverage, TTFT, speed, and model quality remain
unverified; no A100 or nvcc in authoring environment. This change
targets the documented prefill problem, not a measured decode
50 tok/s gain. Keep venv5 unchanged, and freeze new unmeasured
kernel experiments pending the current profile trace.
