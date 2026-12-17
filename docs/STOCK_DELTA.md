# SM80 stock-relative qualification

## What changed and what did not

The native selector does not promise index order or a particular token at an
exact FP32 kth-score tie. Native stock itself may change order or tied IDs
between executions. A valid tied ID can nevertheless refer to a different
value vector in attention and affect the model. Therefore neither forced
index ordering nor unconditional dismissal of model drift is justified.

Only the eager, stock-returning audits and qualification tests change here.
Active/guarded math, dtypes, selector backend, certificate, full-window image
repair geometry, scheduler and launch defaults are unchanged. Paged paired
guarded dispatch remains gated; adaptive trials remain opt-in. A previous
score-bit failure with no cutoff ties is not explained by selector ties.

## 1. Component gates (hard failures)

For each exercised rank, layer, window and actual path, using identical
inputs/causal metadata:

| Check | Required |
|---|---|
| Replicated inputs/metadata and live FP32 stock/owner/repair scores | Exact bits; no tolerance, no comparison of undefined padding |
| Selected IDs | Correct live range/count, no duplicates, valid padding; score multiset exactly equals oracle top-k |
| Non-tied kth score | Exact selected ID set, irrespective of order |
| Tied kth score | Valid selection at exact FP32 cutoff; row-sharded route must still reject and use native repair |
| Scheduler/cache | Correct counts, rollback, request isolation, hit/miss, image identity/changed-image behavior; no loosened invariants |

A stock A/A failure in an invariant is a baseline failure to investigate,
not evidence for candidate acceptance. An actual candidate score-bit failure,
invalid ID, incorrect unique-cutoff set, or omitted required repair is FAIL.
No changed tie break, tolerance, approximate scores or forced sorting.

For the eager prefill shadow, inspect all ranks' `failed_checks`,
`checks`, `selection_deltas_per_rank`, `repair_semantic_selection`,
`repair_score_bits`, and `tie_replay_scope`. The native selector is
repeated on the same stock score tensor, with the same geometry (A/A).
The repaired candidate is independently verified against that tensor (A/B).
Record ordered equality, order-only differences, exact-cutoff tied set
changes and unique-set changes. `repair_exact_set=false` alone is not
a component failure. A partial-repair tied-set change may additionally
reflect launch geometry; not proof of stock-origin drift. Legacy fallback
without an actual replay audit has null A/B, not a fabricated comparison.
`model_quality_gate=NOT_EVALUATED`, including when component status is PASS.
The local-pair scorer has analogous A/A and A/B counts. Neither shadow path
publishes candidate IDs. Shadow timing is not production timing.

Synthetic A100 qualification (separate random and deliberately tied rows):

    torchrun --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py --rows 32 128 --widths 4096 32768 --shadow --selective --ties --repeats 5

Check real 4096x4096 image route and prior failing layer, and text/paged
layer 3 (no ties in the reported failure). Require actual route coverage,
not merely successful fallback or presence of a launch flag. See
SM80_RECOVERY.md. Keep raw rank logs; do not conflate rows across ranks with
independent trials. The forced-tie stress test is not a model-quality sample.

## 2. Compare incremental model error to stock variability

A = the supported pinned stock route for the feature under test, with the
candidate feature OFF. B = identical configuration, with only that feature
ON. For the combined optimized stack also compare to the original supported
A100 baseline, not merely the immediately preceding optimization. Save
checkpoint/draft/tokenizer/overlay revisions, precise commands, hardware and
TP/PP placement, batch/graph/spec/cache settings and route evidence. When
evaluating spec or prefix, that one setting is the intentional difference.
Do not compare different quantization/checkpoints or different prompts.

Use at least 5 independent repeats per arm to screen (prefer 10–20 for
observed drift), matched exact token-ID prefixes across representative real
short prompts, prior divergent cases, 4K/32K/128K/256K and supported long
contexts; include positions around cache/chunk boundaries and near top1/top2
reversals. Same actual tokens, seed, sampling settings, warm/cold conditions,
and offered load. Randomize/interleave arms on equivalent isolated pools
when possible; if rebooting, alternate run order and record cold/warm state.
Disable prefix cache for the first isolated test; evaluate hits vs misses
as a separate controlled experiment.

Prepare one JSON file of fixed, already-rendered token-ID prefixes
(`[{"id":"case-1","ids":[...]}, ...]`); for later positions append the
same known continuation tokens to both, not the output from each arm.
Control ID identifies the saved matched-run manifest; distinct run IDs
identify the captures. Do not reuse a control ID for a different setup.
The collector does not independently certify that servers match the manifest.

    python scripts/stock_delta.py collect --arm stock --url http://stock:8200 --model kimi-k31 --cases cases.json --control-id paired-001 --run-id A1 --repeats 10 --output A.jsonl
    python scripts/stock_delta.py collect --arm candidate --url http://candidate:8200 --model kimi-k31 --cases cases.json --control-id paired-001 --run-id B1 --repeats 10 --output B.jsonl
    python scripts/stock_delta.py compare --stock A.jsonl --candidate B.jsonl > delta.json

The optional VLLM_API_KEY is read from the environment. The server must
support numeric token IDs in logprobs and exact token-list prompts; decoded
strings are not unique token identifiers. Mismatched metadata/prefix/trial
counts or malformed captures are errors, not successes. Keep unfinished
captures separate; rerun with a new filename.

Measure per prefix:
- A/A: all within-stock pairs; A/B: all cross-arm pairs; B/B: within-candidate.
- Absolute change in logprobs of the fixed stock top-2 and the same token IDs
  present in every stock top-logprobs sample. Top-2 gap drift in nats on the
  **same two IDs**, including rank reversals.
- Top1 disagreement rates, novel candidate top1 IDs and top-logprobs support
  changes (not full-distribution distance). Report actual pair and coverage
  counts. Do not compare logits after free-generation prefixes have diverged.

Default zero extra margin is a conservative *screen against the observed
A/A maximum/rate*, not a population tolerance or significance test.
The pair counts differ, pairs are dependent, and finite A/A may underestimate
normal variance. `--margin-nat` and `--rate-margin` optionally apply a
predeclared, task-justified practical budget; do not select it after seeing
results. It does not waive novel top1 or support-change flags.

| Result | Meaning |
|---|---|
| EXCEEDS_OBSERVED_AA (exit 1) | New drift signal; repeat in matched runs, localize to first common-prefix divergence and candidate dispatch. Not automatically a proven kernel defect. |
| INCONCLUSIVE (exit 2) | Too few repeats, missing anchor coverage or invalid capture. Cannot infer no excess. |
| NO_EXCESS_OBSERVED (exit 0) | No excess observed for measured metrics/prefixes; not proof of equivalence. |

No averaging away failing cases. Missing stock-anchor scores never count
as zero. Inspect per-case results, including `incomplete` even when excess
is also present. Report separately per context/route, then repeat suspicious
cases on independent A/A and A/B runs.

## 3. Real decode, multimodal, cache and application gates

The token-list one-step endpoint measures next-token behavior after
prefill, including fixed teacher-forced prefixes. It does **not** exercise
actual recurrent decode/spec verification/rollback at subsequent steps,
does not include image features, and cannot measure full KL, hidden
states or complete perplexity from truncated API logprobs.

For true decode, collect per-step token IDs and target logits/logprobs
from repeated actual generation with the same model history, at least
through the first divergence. Compare A/A vs A/B/B/B only at identical
token histories and equivalent cache state; instrument teacher-forced
runtime decode with identical token stream when deeper histories diverge.
Check verification width/accepted tokens/rollback and both eager and graph
routes. Use the same multimodal payload bytes, layout and processed input
for image comparisons (not token IDs alone). Require cache-state and
warm/cold checks, actual cached-token counters, and changed-image answers
from existing check_image_prefix.py; a strict generated-ID failure needs
stock-off A/A diagnosis rather than assuming a cache defect. Do not waive
wrong answers, corrupted state or isolation failures.

For deployment: compare paired representative task metrics (needle
retrieval, image tasks, coding, reference answer/NLL where full target
scores are available) and uncertainty across prompts; not just token
identity. Predeclare practical non-inferiority margins and sample sizes
for those tasks before results. Require no unexplained excess drift,
no hard invariant failures, exercised intended routes, and no meaningful
quality degradation relative to baseline, with timing (TTFT, TPOT,
throughput, memory/capacity) measured without shadow audits. No change
to operating defaults before real A100 qualification. This branch has
CPU regression evidence only, not a real-model quality/speed approval.
