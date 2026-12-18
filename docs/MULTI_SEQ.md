# Experimental concurrent image service

Use scripts/launch.py on a separate TP8 PP4 test pool. Keep the same flags
on every rank. Set the local paths, head and interface and change RANK per node.

    python scripts/launch.py --layout 4n-tp8-pp4 --rank "$RANK" --head "$HEAD" \
      --iface "$IFACE" --model "$MODEL" --draft "$DRAFT" --port 8421 \
      --pp-layers 24,23,23,23 --context 1048576 --batch-tokens 4096 --mem 0.96 \
      --graph decode --spec 4 --experimental-spec-pp --pack-dsa --fused-markov \
      --marlin-situ-qdq --prefill-shard guarded-rows --prefill-key-reuse \
      --image-fast-prefill --image-route-stats --multi-seq-fallback --seqs 8

Dry run first. Set VLLM_API_KEY and append --run for the test service.
Start with --seqs 2, repeat at 4 and 8. Use the same limit for the client.

    python scripts/smoke_multi_seq.py --base http://127.0.0.1:8421/v1 --seqs 8

The limit is scheduler capacity. It does not reserve eight million tokens.
A mixed step invalidates singleton acceleration for its participants. A
later fresh singleton can qualify again. Stock prefill still uses the same
configured decode stack. Prefix is optional. Paged owners and decode sharding are excluded.
Use --image-stock-prefill instead of --image-fast-prefill for a control
with stock image prefill and eligible singleton text acceleration.

Check actual scheduled counts in SM80 concurrent logs. Client overlap alone
does not prove batching. Verify route=image and handled > 0 on the isolated
requests, then repeat with stats off for timing. Compare startup KV capacity,
C1 TPOT, long TTFT, per-client latency, total output tokens/s and acceptance
against the previous C1 profile. Verify mixed responses and model quality.
For partial GPU coverage see below. Roll back with --seqs 1 and remove
--multi-seq-fallback.

## Concurrent guarded rows (experimental)

Replace --multi-seq-fallback with --multi-seq-prefill in the command above.
Keep --image-fast-prefill, --prefill-key-reuse and --image-route-stats.
Run the same 2, 4 and 8 client waves for each arm on an isolated pool.

1. Audit with --graph eager --prefill-shard shadow-rows. Inspect
   SM80_INDEXER_AUDIT for mode shadow-rows, chunk_requests > 1, PASS,
   exact live scores, valid selections, and no failed_checks. Separately
   exercise mixed_decode=true. A singleton chunk does not validate a
   multi-request chunk. Confirm reused_pairs > 0 for pair coverage.
2. Candidate uses --graph decode --prefill-shard guarded-rows. Confirm
   scheduled > 1 and handled > 0 in the same worker prefill record.
   Decode rows are never sent to the prefill scorer. A batch with both
   kinds uses only the prefill chunk's query and output slices.
3. Compare against --multi-seq-fallback at the same limit. Disable stats
   for timing. Restore the fallback flag if coverage or parity fails.

Fresh text and image requests are tracked by ID across scheduler reordering.
Unknown, resumed or unsupported participants cause stock fallback for that
step. Request-local keys use the existing half-open row bounds. Adjacent
queries share key tiles only for equal starts. Any rejected row triggers
full-window native repair. Small or incompatible chunks may bypass sharding.
Host verification: TRITON_INTERPRET=1 python tests/offline_multi_seq.py

## Concurrent image prefix caching and benchmark

On a fresh isolated server use the launch example above with --seqs 8.
For the reference use --multi-seq-fallback without --prefix. Restart with
--multi-seq-prefill instead, first without --prefix and then with --prefix.
Keep image-fast and key reuse. Prefix reuse is native vLLM. A new request
with computed tokens causes stock scoring for the participating step,
including other requests in that step. Cold eligible batches can still shard.
The fallback control above runs cache-off to isolate the change.

Run one command per server in order, with VLLM_API_KEY set and unique files.
Use fresh caches, especially when replaying an identical reference nonce.

    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --out control.json
    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --reference control.json --out fast.json
    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --reference fast.json --prefix --out cached.json

Each run uses 3 rounds at each client count 1,2,4,8 with cold prompts,
reverse-order repeats, changed images with unchanged text clients, and
repeats of that wave. Labels precede the image. Long hits (>=4096 tokens)
must follow the repeat pattern. A wrong answer fails. STRICT_IDS_INCONCLUSIVE
returns nonzero but retains a semantically correct report for comparison.
Inspect repeat_id_differences and id_differences separately. Client concurrency
does not establish scheduler occupancy or GPU parity. Check worker logs too.

Ratios are candidate/reference per matching wave. TTFT starts at request send
and ends at the first streamed token ID, including reasoning. TPOT uses first
to last token event divided by output length minus one. Single-event answers
have no TPOT. total_tok_s includes prefill and uses the whole wave wall time.
Short answers and speculative bursts limit timing precision. These are
client observations, not isolated kernel timings. The probe requires streamed
token IDs and final usage. Missing telemetry fails the probe.

## Prefix release candidate

The operator reported the following on 4d39d16, TP8 PP4, spec4, graph decode.
Fallback C8 delivered 87.9 total output tokens/s with 2,376,108 KV tokens.
Concurrent guarded rows lost 4.5% C8 throughput against fallback. Adding native
prefix reuse to concurrent guarded rows gave 45/45 long hits on repeat waves
and 2.15–3.32x repeat throughput versus concurrent guarded rows without cache.
All sampled answers passed. Strict IDs were inconclusive. Eager shadow covered
two prefill requests in a chunk. C8 clients do not imply eight in one chunk.
Live mixed decode coverage is pending.

The new fallback plus prefix combinations have no GPU results yet. Keep the
stable C1 wrapper unchanged. Use isolated servers and the launch example at
the top, removing --image-route-stats for timing. Run this matrix separately
for --image-fast-prefill and --image-stock-prefill. Keep --multi-seq-fallback
and --seqs 8 in both arms. Use a fresh cache per replay and separate output
directories per policy. Set BASE to the current server URL ending in /v1.

    # Without --prefix
    python scripts/bench_multi_seq.py --base "$BASE" --out off.json
    python scripts/bench_prefix_workloads.py image --base "$BASE" --out image-off.json
    python scripts/bench_prefix_workloads.py coding --base "$BASE" --out code-off.json
    # Restart with --prefix
    python scripts/bench_multi_seq.py --base "$BASE" --prefix --reference off.json --out on.json
    python scripts/bench_prefix_workloads.py image --base "$BASE" --prefix --reference image-off.json --out image-on.json
    python scripts/bench_prefix_workloads.py coding --base "$BASE" --prefix --reference code-off.json --out code-on.json

Image probes target 131072 and 262144 tokens (5% tolerance), with first,
repeat, image substitution and repeat after substitution. Coding replays
a synthetic 1024-function file and four cumulative turns with fixed correct
assistant history. Warm reuse must cover at least 90% and 4096 tokens.
Failure is a probe result, not proof of corruption (check eviction and
tokenization). Inspect actual prompt lengths, cached counts and TTFT.
STRICT_IDS_INCONCLUSIVE preserves JSON. Review answers and ID differences
separately. For C1 stock omit --multi-seq-fallback and use --seqs 1.

## Forced mixed layout

    torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py --mixed-layout

Use an isolated TP8 A100 host with the overlay installed. This component
test puts 1, 5 or 35 sentinel decode rows before 2–8 prefill requests, runs
shadow and guarded windows, checks native selection validity and verifies
the untouched decode and tail rows. Counts stress offsets independently
of the live scheduler limit. This bypasses scheduler and metadata creation.
Keep live coverage pending until worker audit records show mixed_decode=true
with PASS, no failed checks, and a real image window. Roll back by removing
--prefix or redeploying the unchanged stable C1 profile.

## CPU review after d86665c

Pinned scheduler a6e87997 resets num_computed_tokens on preemption, sends
preempted_req_ids, and later sends a full NewRequestData. Both routers now
keep the ID ineligible until finished_req_ids. Other fresh IDs can qualify.
This addresses unintended dispatch. No observed corrupt output was attributed
to the old behavior. Run from the overlay repository with PYTHONPATH=overlay.

    python -m unittest discover -s tests -p test_multi_seq.py
    python tests/replay_prefix_hash.py pinned
    python tests/replay_sm80_scheduler.py pinned
    TRITON_INTERPRET=1 python tests/offline_mixed_decode.py
    TRITON_INTERPRET=1 python tests/offline_sm80_decode.py

The 10,000 randomized steps exercise the real routers with synthetic scheduler
outputs including finish/cancel, preemption, re-admission and reordered IDs.
The separate scheduler replay checks pinned speculative scheduling fragments.
The 432 image substitutions execute pinned block extra-key and parent hash
functions with synthetic identifiers, fixed tokens and a test digest. They
check which blocks may match before and after a changed image, assuming
distinct accurate image IDs. They do not exercise encoder hashing, eviction,
KV transfers, or physical memory. The mixed replay extracts indexer slice
assignments and runs both Triton scorers on CPU (14 compact layouts).
It uses a score buffer in place of the top-k destination. The TP8 synthetic
GPU test is still needed for native top-k, repair, and collectives.

    python scripts/check_sm80_replay.py multi worker*.log
    python scripts/check_sm80_replay.py mixed worker*.log
    python scripts/compare_multi_seq.py off.json on.json

The two log gates require model-layer shadow audits, respectively two or more
prefill participants and an actual mixed_decode flag. Neither establishes
per-row image provenance. image_window in batch routing means an image was
present in the scheduled batch, possibly in another chunk or decode.

Compare distinct bench_multi_seq runs with identical nonce, model and round
count. Generate B with --reference A. AA compares each control phase with
its paired repeat, AB matches the same phase across servers and BB compares
candidate repeats. With cache enabled BB includes cache-state effects.
Counts use full sequence IDs. The exploratory interval resamples complete
rounds within each concurrency, phase and modality. Below ten rounds or
without variability it reports INCONCLUSIVE. REVIEW_EXCESS means the lower
95% bootstrap endpoint exceeds zero (exit 2). No multiplicity correction.
Inspect the reports for inconclusive strata even on exit 0. No outcome
proves distributional equivalence. Use stock_delta.py for fixed-prefix
next-token logprob analysis on supported text requests. Use a separate
image-stock control when studying absolute differences from stock.

### TP8 replica input reproducibility

The original mixed-layout harness used each worker's ambient RNG. An operator
observed replica mismatches on ranks 1–7 at count 2, decode 1. A diagnostic
rerun with a shared seed of 2027 passed all 42 synthetic A100 cases (21
shadow audits and 21 guarded selections). The repository harness now starts
a private device generator at 2027 for each exercise, including both modes.
This differs from seeding once per process. The reported GPU run used the
diagnostic script. A rerun of this revision and live scheduler coverage
remain separate checks.

## Long cold image experiment (development only)

Operator report for a3b9ce2: repository mixed-layout test passed on A100.
With fallback, prefix enabled and eight slots, 131K/262K cold TTFT was
28.5/84.0 s for image-stock and 26.3/73.1–74.6 s for image-fast. Repeat
latency was approximately 0.38/1.25 s for both. All sampled answers passed,
strict IDs inconclusive. Keep image-stock + fallback + prefix as the
operational candidate. The earlier 18/36 s text numbers used another setup.

Hypothesis: one rejected row forces the default image-fast window to replay
in full. --image-selective-repair reuses the existing guarded text repair
planner for singleton image windows. Every rejected run uses native scoring
and selection. More than eight runs still trigger full repair. Launch geometry
and tied IDs can change. Multi-request fallback remains stock. No paged owner,
decode sharding or --multi-seq-prefill. Do not use for production yet.

On an isolated test pool retain the documented TP8 PP4 spec4 flags. For
diagnosis set --seqs 8 --multi-seq-fallback --image-fast-prefill
--prefill-key-reuse --image-route-stats without prefix. Compare the default
and trial. Add --image-selective-repair only to the trial. First audit trial
with --graph eager --prefill-shard shadow-rows using the image smoke test.
If no partial repair was seen, use longer prompts. Check all worker logs.

    python scripts/check_sm80_replay.py selective worker*.log

Require PASS_COMPONENT including at least one partial repair. Inspect
handled_rows, rejected_rows, recomputed_rows, full_windows, stock_rows per
worker step. Missing counters are zero. Compare the same ranks across runs.
Stats can force host synchronization. Disable stats for all latency runs.

Use --graph decode --prefill-shard guarded-rows. Start each arm separately,
run one client, and keep prefix off. Repeat at --seqs 1 without fallback to
isolate graph capacity. Use fresh output names per configuration.

    python scripts/bench_prefix_workloads.py paired --base "$BASE" --out full.json
    python scripts/bench_prefix_workloads.py paired --base "$BASE" --reference full.json --out trial.json

Each round compares text and image on one server. Actual prompt lengths
must match within 1%. Compare TTFT and image_over_text. Also replay image
workloads including changed images before considering promotion. For longer
synthetic cumulative coding tests use a fresh server per arm (off then on).

    python scripts/bench_prefix_workloads.py soak --base "$BASE" --out off64.json
    python scripts/bench_prefix_workloads.py soak --base "$BASE" --prefix --reference off64.json --out on64.json

Each round uses 64 fixed-history turns. This does not measure live agent
tool calls or establish long-term reliability. ID differences remain visible.
