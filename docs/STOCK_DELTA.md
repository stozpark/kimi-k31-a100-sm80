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

## 4. Continuous decode qualification (opt-in diagnostics, 2026-12-25)

The legacy `stock_delta.py collect/compare` remains the one-token,
fixed-prefill screen. Use `decode_delta.py` for **one actual multi-token
generation request**, not a loop of new one-token requests. All API
logprobs are numeric token IDs, raw target logprobs from the pinned engine
(`--logprobs-mode raw_logprobs`, temperature 0). The client verifies the
returned prompt IDs against the exact input list and output IDs against
every logprob row; lengths, finish reason, sampling parameters, request
IDs, arms, run IDs and trial matrix must match. Top-logprobs are truncated;
a missing or clipped stock anchor is not a zero. If the endpoint cannot
provide valid target logprobs under a particular speculative route,
qualification is incomplete; do not silently fall back to token strings
or a fresh prefill. The pinned rejection sampler passes the raw target
logit rows into its top-k score routine in raw-logprobs mode; runtime
row alignment under DSpark still needs A100 confirmation.

For a case and cache phase, at position t group trials by the exact common
generated history y[0:t] (plus the already-verified prompt identity).
Reuse the stock top-2/stable-ID logprob metrics from section 2 for all
A/A, A/B, B/B pairs in each history group. Report sequence disagreement
rates and every pair's first differing token, 0-based position, hash of
common history, both selected IDs, both arms' scores on those same IDs
and their gap drift. A length/finish-only difference has no two token
scores. One-sided histories and missing anchor coverage remain explicit
and inconclusive. Compare no position after the pair's histories diverge.
Even identical full IDs do not waive a larger logprob error.

The new collector preserves exact case identity, shuffles cases by trial,
uses distinct request IDs, and writes JSONL exclusively. Run at least ten
repeats for the diagnostic campaign (five minimum per common history);
repeat on independently restarted A/A and A/B pools, alternate run order,
and keep the manifest. The declaration of cache/spec/graph is not itself
route evidence; scheduler trace and API metrics are checked separately.
An A/A comparison across restarts can use A1 in the stock arm and A2
in the candidate arm with the *identical* configuration, before testing B.
The within-A1 A/A pairs remain in every report. Do not pool differing
prompts, graph modes, cache phases or independent experiments into one
tolerance.

### 4.1 Actual speculative and cache state observation

The installer is deliberately **outside the production overlay**.
It checks the exact pinned scheduler blob
`dc2bb6f2d29dc292248a61c74286c6d93d6c2089` from upstream
`a6e87997b5ae45214ec82fc8809ea1ed859579a3`, inserts only diagnostic
reads/logging, compiles the result, and refuses different or already
patched source. Apply only in a disposable serving environment on every
node. The launcher checks the installed patched scheduler SHA256 before
starting a qualification server, and enables per-request detailed spec
metrics, prompt-cache counters, raw logprobs and CUDA graph metrics.

    # In the disposable test environment (already built with this repo's overlay)
    VLLM_TREE=$(python -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).resolve().parent.parent)')
    python scripts/install_decode_trace.py "$VLLM_TREE"          # validate only
    python scripts/install_decode_trace.py "$VLLM_TREE" --apply  # test environment only

Do not apply this to the live :8200 installation. No default launch or
kernel math is changed. A traced run is not a timing run. Logs include
generated token IDs, request identity, hashed block allocations and
multimodal identifiers; retain them privately. The diagnostic launcher
restricts HTTP to loopback. Avoid dual-writing or merging duplicate log
streams; collect the scheduler log once per isolated server/run.

A scheduler record is tied to the API response ID (completion adds a
subrequest suffix); join rejects ambiguous/missing matches and checks the
contiguous sequence of emitted IDs. Records contain the output position
before sampling, raw generated IDs and stop-trimmed IDs; actual scheduled
request count, graph runtime mode and padded/unpadded width;
scheduled draft width, runner-reported drafted/verified counts,
accepted and rejected draft counts; computed/placeholder frontiers
immediately before and after rejection; final computed tokens,
placeholders, in-flight tokens and cache publication frontier; group
block counts and local allocation fingerprints; multimodal feature
identifiers and offsets/lengths.

The log analyzer checks the pinned rollback arithmetic
`rejected = scheduled - accepted`, `accepted = max(raw_generated -
sampled, 0)`, non-stale computed/placeholder decrements, no stale rollback,
stop-trim accounting, and the fully drained committed history frontier.
If cache publication occurred, its frontier must equal
computed minus in-flight. Cross-check detailed API acceptance totals,
histogram and per-step drafted/verified/accepted arrays against scheduler
observations. If the runner did not report counts, the scheduled-width
fallback is explicitly tagged and incomplete. Both nonzero accepted
drafts and real rejections are required under spec-on. Report actual
verified-width and accept/reject histograms, not assumed spec width or
rejections estimated from TTFT/TPOT. Join the first mismatch to its
containing and immediately preceding scheduler steps in both arms,
including a mismatch inside a multi-token verification step. This is
temporal localization, not proof that the rollback caused the mismatch.

For cache-off require no reported hit; the traced prefix flag and actual
cached-token counts are recorded (missing counter is incomplete).
For a paired cache-on text cycle use the pinned dev endpoint to clear
prefix cache before each cold request; it must explicitly return
`{"success": true}`. Require cold cached tokens = 0 and warm reuse >=
the predeclared minimum; for long prompts set the minimum appropriate
to the context/block alignment (e.g. >=90% of prompt length when testing
long-prefix reuse). Do not use this endpoint on production. An encoder
cache, physical KV tensor content or Mamba/KDA state slot correctness
cannot be certified by a logical frontier or block allocation fingerprint.
Physical block IDs/fingerprints are local, not an A/B equality criterion.
The trace does not instrument discarded preempted outputs or kernel tensor
contents; any observed stale/incomplete execution is not a route pass.

### 4.2 A100 commands (diagnostic, not executed by CPU tests)

Use four isolated nodes with TP8 x PP4 and the same local checkpoint,
draft, tokenizer, pinned overlay, precision and private interface. On
**each** node set RANK=0..3, HEAD, IFACE, MODEL, DRAFT. Set a test
VLLM_API_KEY in the environment. Keep the logs and run manifest. Example
launcher (bash; use fresh port/pool and output per run):

    # choose values per matrix row; do not use the production port
    RUN=A4-off-decode-01
    SPEC=4; CACHE=off; GRAPH=decode; IMAGE=stock
    PORT=8421; MASTER_PORT=29511
    F=(--layout 4n-tp8-pp4 --rank "$RANK" --head "$HEAD" --iface "$IFACE"
       --model "$MODEL" --port "$PORT" --master-port "$MASTER_PORT"
       --pp-layers 24,23,23,23 --context 1048576 --batch-tokens 4096 --mem 0.96
       --graph "$GRAPH" --spec "$SPEC" --pack-dsa --marlin-situ-qdq
       --prefill-shard guarded-rows --prefill-key-reuse
       --multi-seq-fallback --seqs 8 --image-route-stats --decode-qualification
       --api-key-env)
    F+=(--image-"$IMAGE"-prefill)
    if [[ "$SPEC" != 0 ]]; then
        F+=(--draft "$DRAFT" --experimental-spec-pp --fused-markov)
    fi
    if [[ "$CACHE" == on ]]; then
        F+=(--prefix)
        export VLLM_SERVER_DEV_MODE=1  # isolated loopback pool; required for text test reset
    else
        unset VLLM_SERVER_DEV_MODE
    fi
    python scripts/launch.py "${F[@]}"  # dry-run first
    mkdir -p reports
    set -o pipefail
    NO_COLOR=1 python -u scripts/launch.py "${F[@]}" --run 2>&1 | tee "reports/$RUN-rank$RANK.log"

On rank 0, when healthy, use the client commands below. For ordinary
text sequence cases (short, 4K, 32K, 128K, 256K, supported longer) create
the existing section-2 JSON token-list manifest. Keep room for
max_tokens within max-model-len and real cache capacity; do not assume
eight 1M contexts fit. Include prior divergent prompts, chunk/page
boundaries and realistic coding/retrieval. Do not invent token IDs.
A fresh cache-off pool is safe for repeated prompts; use a separately
chosen set of long cases for cache cold/warm resets. Example A/A, A/B
spec campaign on sequentially restarted pools (only spec bundle
differs between A and B; graph/cache remain fixed):

    BASE=http://127.0.0.1:8421
    # on spec0/cache-off/decode A1
    python scripts/decode_delta.py collect --arm stock --url "$BASE" --model kimi-k31 --cases cases.json --control-id spec-decode-01 --run-id A0-1 --cache off --spec 0 --graph decode --repeats 10 --max-tokens 128 --ignore-eos --output reports/A0-1.jsonl
    # restart identical spec0/cache-off/decode A2
    python scripts/decode_delta.py collect --arm candidate --url "$BASE" --model kimi-k31 --cases cases.json --control-id spec-decode-01 --run-id A0-2 --cache off --spec 0 --graph decode --repeats 10 --max-tokens 128 --ignore-eos --output reports/A0-2.jsonl
    # restart spec4/cache-off/decode B1 (adds draft/experimental-spec-pp/fused-markov)
    python scripts/decode_delta.py collect --arm candidate --url "$BASE" --model kimi-k31 --cases cases.json --control-id spec-decode-01 --run-id B4-1 --cache off --spec 4 --graph decode --repeats 10 --max-tokens 128 --ignore-eos --output reports/B4-1.jsonl
    python scripts/decode_delta.py compare --stock reports/A0-1.jsonl --candidate reports/A0-2.jsonl --stock-log reports/A0-1-rank0.log --candidate-log reports/A0-2-rank0.log > reports/AA-decode.json
    python scripts/decode_delta.py compare --stock reports/A0-1.jsonl --candidate reports/B4-1.jsonl --stock-log reports/A0-1-rank0.log --candidate-log reports/B4-1-rank0.log > reports/AB-decode.json

Use RUN=A0-1, A0-2, B4-1 respectively in the launch command above; collect
the actual scheduler log, normally rank 0. If engine logs are on another
node, pass the actual logs with repeatable --stock-log/--candidate-log.
Do not pass a concatenated stream and its component logs together.
Repeat with GRAPH=eager and a new control ID/file set, then isolate
eager vs graph at fixed SPEC. Spec0 vs spec4 above tests the entire
speculative bundle (including fused Markov); to isolate the fused Markov
feature itself keep spec4 and launch without --fused-markov in A. Test
ordinary natural EOS termination as a separate matched run (omit
--ignore-eos in both arms). For each pair, do not change flags other
than the intended feature or its necessary dependencies.

Prefix qualification at fixed spec4/graph decode using long cases
(>4096 tokens); both captures contain paired cold/warm phases. Off arm
does not call the reset endpoint. Actual reset success is required in B.

    # cache-off spec4 graph-decode, RUN=P0-1
    python scripts/decode_delta.py collect --arm stock --url "$BASE" --model kimi-k31 --cases long_cases.json --control-id prefix-01 --run-id P0-1 --cache off --spec 4 --graph decode --paired-cache --min-cached 4096 --repeats 10 --max-tokens 128 --output reports/P0-1.jsonl
    # cache-on spec4 graph-decode, RUN=P1-1, isolated dev mode on
    python scripts/decode_delta.py collect --arm candidate --url "$BASE" --model kimi-k31 --cases long_cases.json --control-id prefix-01 --run-id P1-1 --cache on --spec 4 --graph decode --paired-cache --allow-prefix-reset --min-cached 4096 --repeats 10 --max-tokens 128 --output reports/P1-1.jsonl
    python scripts/decode_delta.py compare --stock reports/P0-1.jsonl --candidate reports/P1-1.jsonl --stock-log reports/P0-1-rank0.log --candidate-log reports/P1-1-rank0.log > reports/prefix-decode.json

Separate contexts into files if min_cached must vary. A cold-off vs
cold-on and a repeat-off vs warm-on are distinct comparisons; do not
pool them or treat a cache-state difference as an accidental mismatch.
For a fixed history where A/B first diverged, export exact replay
prefixes and reuse the legacy one-step screen with both pools cache-off:

    python scripts/decode_delta.py replay-cases --stock reports/A0-1.jsonl --candidate reports/B4-1.jsonl --cases cases.json --output reports/first-divergence-prefixes.json
    python scripts/stock_delta.py collect --arm stock --url "$BASE" --model kimi-k31 --cases reports/first-divergence-prefixes.json --control-id fixed-replay-01 --run-id replay-A --repeats 10 --output reports/replay-A.jsonl
    # restart the other matched server
    python scripts/stock_delta.py collect --arm candidate --url "$BASE" --model kimi-k31 --cases reports/first-divergence-prefixes.json --control-id fixed-replay-01 --run-id replay-B --repeats 10 --output reports/replay-B.jsonl
    python scripts/stock_delta.py compare --stock reports/replay-A.jsonl --candidate reports/replay-B.jsonl > reports/fixed-replay.json

This replay is a fresh prefill of the same history, not teacher-forced
runtime recurrent replay; comparing it to live decode is diagnostic
only. If the live mismatch disappears, investigate decode/rollback/cache
and verify with a real forced-history worker test; do not assert a
localization merely from the disappearance. Teacher-forced continuation
after divergence and physical cache-state parity remain separate GPU work.

### 4.3 Multimodal/concurrency

Use the existing synthetic correct-answer waves at C1/2/4/8 with
`--decode-logprobs --spec 4 --graph decode` (new, opt-in).
It captures prompt-ID and exact request payload hashes including image
bytes, and per-token target scores including reasoning. Keep phase
(cold/repeat/changed/changed_repeat), expected image/text answer and
cache-hit checks. The comparator compares the same first-difference
positions and raw token-ID scores, plus descriptive AA/AB/BB logprob
metrics along their shared history. AA is one phase/repeat pair per
request, not a population tolerance; candidate BB mixes cache states
when prefix is on. If the AA history diverged earlier, the AB first
difference cannot be calibrated there. Identical sequence IDs do not
hide score-only excess. All rounds showing constant positive ID excess
is a review signal, not a fabricated bootstrap CI. Compare multi
processed feature identifiers/layout from the scheduler logs, not
just rendered token IDs. Physical processed tensor equality still
requires worker tests.

    # RUN=M0-1; image-stock, prefix off, spec4, graph decode, seqs8
    python scripts/bench_multi_seq.py --base "$BASE/v1" --repeats 10 --decode-logprobs --spec 4 --graph decode --out reports/M0-1.json
    # RUN=M1-1; same profile, prefix on, fresh server/cache
    python scripts/bench_multi_seq.py --base "$BASE/v1" --repeats 10 --decode-logprobs --spec 4 --graph decode --prefix --reference reports/M0-1.json --out reports/M1-1.json
    python scripts/compare_multi_seq.py reports/M0-1.json reports/M1-1.json --control-log reports/M0-1-rank0.log --candidate-log reports/M1-1-rank0.log > reports/multi-decode.json

If the benchmark exits STRICT_IDS_INCONCLUSIVE but preserves valid JSON,
still run the comparator; wrong answers or invalid cache patterns remain
hard probe failures. Repeat IMAGE=fast vs stock, prefix off first, then
prefix on separately. The existing multi comparator requires cache-off A;
for same-cache-state independent warm comparisons use the text paired
collector and extend multi with independently repeated warm inputs.
For the prefix-on image-fast arm compare also against original image-stock
cache-off baseline. Use separate fresh pools/nonce references. Client
C8 does not prove actual eight-way decode; inspect scheduler batch-size
histograms and image routing logs. Keep graph/eager, actual exercised
route, image substitution and prefix reuse coverage separate.

### 4.4 Decision gates (predeclare before seeing results)

| Observation | Decision |
|---|---|
| Actual wrong answer, invalid token/state/cache invariant, rollback arithmetic failure, runtime graph configuration contradiction, processed image identity mismatch | FAIL / hold. Stock invariant failures also hold, regardless of A/B. |
| A/B or B/B logprob/gap/top1/support excess over observed A/A; constant positive sequence excess | REVIEW / reproduce independently and localize earliest shared history; not automatically a proven kernel defect. |
| Missing token score/anchor, partial capture, insufficient per-history repeats, absent detailed runtime trace/counters, unmatched scheduler request, unavailable actual graph path or no real accept/reject coverage with spec-on | INCONCLUSIVE / rerun or fix observability, never count as zero. |
| No measured excess + exercised declared routes + observed scheduler invariants pass | Diagnostic screen only; NOT deployment approval. |

For text `decode_delta.py compare`, exit 1 means a numeric excess or
observed runtime invariant failure; 2 means invalid/incomplete evidence
or a runtime gate not evaluated; 0 means no excess in the measured
scope and the observed scheduler invariant screen passed. Inspect
both runtime gates and all case/phase statuses, including missing
coverage on excess reports. For multi, diagnostic exit 2 flags any
review signal, missing/failed trace or input gate. Legacy ID-only
reports remain readable and do not claim logprob equivalence; inspect
ID strata even on exit 0. Diagnostic `history_screens` are descriptive
paired observations, not an independently replicated estimated margin.

Before serving: verify real graph FULL on recurrent decode in a graph
arm and NONE in eager; inspect actual verified widths, accept/reject
histogram including zero/partial/full acceptance and relevant rollback
boundaries; require actual C1/2/4/8 batch coverage, valid hit/miss and
image behavior. Keep the component gates in section 1. The user must
predeclare task quality/NLL and performance budgets (TTFT/TPOT/capacity)
and rerun without debug/score collection or dev endpoints for clean
timing. Do not loosen a component invariant to satisfy timing.

CPU only: stdlib HTTP/streaming fixture and exact pinned scheduler
source rollback replay are tested by `tests/test_decode_delta.py`.
Run with a pristine copy of the pinned scheduler (verify its git blob):

    KIMI_PINNED_SOURCE=/path/to/pinned/vllm-source python -m unittest discover -s tests -p test_decode_delta.py
    python -m unittest discover -s tests -p test_stock_delta.py
    python -m unittest discover -s tests -p test_harness.py
    python -m unittest discover -s tests -p test_stable_profile.py

Nothing in this extension is a real A100 model-quality, physical
KV/SSM-state, multimodal tensor parity, or performance result.
