# Phase 6 validation on a separate TP8 PP4 pool

Use the same checkpoint, DSpark draft, tokenizer and overlay on every rank.
Do not mix the restricted stable launcher with experimental flags. Compare
one change at a time. Preserve all rank logs. No new GPU results are claimed.

## Image prefill and prefix
1. Start with --graph eager --prefill-shard shadow-rows --prefill-key-reuse
   --image-fast-prefill --image-route-stats. Replay the 4096 by 4096 case.
   Require a real image route, exact live score bits, valid top-k scores/IDs,
   unique-cutoff set parity, native repair of tied rows and no failed_checks
   on any rank. Check that at least one tied window ran full repair.
   repair_exact_set is now an observation, not a gate for valid cutoff ties.
   Inspect selection_deltas_per_rank (stock A/A and repaired A/B); a component
   PASS is not evidence of model parity. Run the following on a fresh isolated run.
   Image route evidence is attached to each window, including when the same
   server also processes text. Text-only windows keep selective repair.

       python scripts/check_sm80_replay.py image image-run.log

   Require PASS_COMPONENT before testing active image prefill. Use the stock-relative quality
   protocol in [STOCK_DELTA.md](STOCK_DELTA.md).
2. After shadow passes, use --graph decode --prefill-shard guarded-rows
   --prefill-key-reuse --image-fast-prefill on both arms. Set VLLM_API_KEY.
   Run the first command without --prefix. Restart with --prefix on an
   empty cache for the second. The new launcher requests cache counters.

       python scripts/check_image_prefix.py --base http://localhost:8200/v1 --model kimi-k31 --save-reference ref.json
       python scripts/check_image_prefix.py --base http://localhost:8200/v1 --model kimi-k31 --compare ref.json

   A/A variation can fail the strict ID gate. Repeat prefix-off to measure
   this separately. Never infer cache correctness from the answer alone.
   This is a synthetic color/text test, not an OCR or general quality gate.

## Paged DSA
With Torch and Triton 3.4.0 installed, run from the repository root:

    python tests/offline_paged_pair.py
    TRITON_INTERPRET=1 python tests/offline_paged_pair.py
    python tests/gpu_paged_pair_parity.py

The first two need no GPU. The last requires the installed overlay and
reports exact live scores and timings, including per-lane vs single page
lookup on aligned pages. A 64-key tile at 64t fits one page when 64 divides
the page size. Logical key j maps to table[j//P] * stride_page + 128*(j%P).
Its scale starts at page base + 128*P + 4*(j%P). No heads are concatenated.
Use --text-only --graph eager --prefill-shard shadow-rows --prefill-key-reuse
--prefill-paged-kv shadow. Require layer 3 coverage including the 4096 case,
exact scores, valid IDs and unique-cutoff repaired sets. Record valid tied-set
changes against stock A/A. Check a fresh combined log with

    python scripts/check_sm80_replay.py paged paged-run.log

The checker exits 0 for component coverage, 1 for failure and 2 for
inconclusive evidence. Missing windows, incomplete TP8 checks and old
schemas cannot qualify a path. The check covers the recorded failure
shape, not all model layers or the model-quality gate.

After a passing shadow run use a separate text-only test server with
--graph decode --prefill-shard guarded-rows --prefill-key-reuse
--prefill-paged-kv guarded --paged-owner-trial. Look for
`SM80 paired paged owner committed`. Without the trial flag, paired
guarded calls still use gathered KV. The flag does not read prior logs.
See [PAGED_ROWS.md](PAGED_ROWS.md) for rollback.

## Adaptive verification
Use --seqs 1 --spec 4 --experimental-spec-pp --draft-mode greedy-standard
without fused Markov, KDA verify or static PP. Test both --graph eager and
--graph decode. Control uses --adaptive-spec alone (fixed synchronous 4).
Candidate adds --adaptive-trial. Verify scheduling logs for drafts=4 and
drafts=2 with the expected budget, then check acceptance, generated IDs,
TTFT and TPOT on repeated identical prompts; compare fixed-prefix logits and
actual decode on shared token histories against repeated synchronous stock. A run with only dropped drafts
is inconclusive. Scheduled rows must cover all drafts plus a bonus row.
A missing real token before scheduling discards obsolete proposals. Any
remaining violation stops before advancing computed counts. The worker
assertion remains enabled. The original crash has no captured scheduler
state, so its precise cause still needs live confirmation.

## Offline extensions based on stock-delta validation

Use docs/STOCK_DELTA.md for tie semantics. Correctly selected tied IDs
can differ while producing different attention outputs. A semantic pass
alone does not qualify the model. Run repeated stock and candidate controls.
For the two-image suite append --multi to both check_image_prefix.py runs.
It adds a repeated pair, a changed second image after shared text, a swap
and a revisit. It requires two-image support and cache counters. A strict
response-ID mismatch needs an independent A/A investigation.

Run python tests/replay_sm80_scheduler.py PATH_TO_PRISTINE_VLLM at the pinned
revision. It extracts the actual DSpark Markov loop, draft update, scheduling
expressions and runner assertion. Synthetic token logits, request counts,
capacity limits and a simulated PP frontier replace actual workers. The
control schedules four draft rows without a real token and needs five logits.
The trial drops stale drafts and defers a running request at the in-flight
frontier. This is one reproducer, not evidence of the original PP state.

The opt-in --decode-single-page uses one logical page per aligned 64-key
tile in small unpaired SM80 decode. It leaves the reduction unchanged.
Compare the two flags with tests/gpu_paged_pair_parity.py on A100. Run
tests/offline_sm80_decode.py with and without TRITON_INTERPRET=1 for
CPU parity and SM80 compilation respectively. Live token parity and speed
are still required before changing any deployment profile.

## Marlin E8M0

Default builds retain the pinned code path. For codes 1 through 254 the
BF16 scale is exact. Default code 0 maps to zero, and 255 maps to infinity.
To test the exact decoder in a *separate clean build*, set
NVCC_PREPEND_FLAGS=-DKIMI_SM80_EXACT_E8M0=1 for NVCC compilation of the
Marlin extensions. Verify the actual build flags and avoid reusing binaries.
The optional mapping yields 0x0040 for 0 and 0x7fc0 for 255. A NaN scale
is a checkpoint anomaly to investigate. Do not assume downstream arithmetic
preserves subnormals simply because the decoder does.

    python scripts/kimi_a100_address_state_checks.py --scan-only --checkpoint MODEL
    python tests/inspect_sm80_e8m0.py PATH_TO_PRISTINE_VLLM --nvrtc LIBNVRTC_PATH --dump CUOBJDUMP_PATH

### Choosing the decoder for a checkpoint

**Keep the existing Marlin fast path if a full scan of the deployed
checkpoint finds no E8M0 code 0 or 255.** Codes 1–254 decode identically
in both paths. Leave `KIMI_SM80_EXACT_E8M0` unset. No rebuild is needed
for an existing default build.

The scan-only command checks model.safetensors.index.json against all
tensor names and shard locations. It exits 0 for clean matched layouts,
1 for exceptional codes or execution errors, 2 for incomplete coverage.
Inspect the JSON status. Invalid or truncated data raises an error.
Confirm that
the scan covered every E8M0 scale tensor used by Marlin. The scanner omits
zero-valued counters. Treat absent counters as zero only after confirming
nonzero scan coverage and resolving any unmatched or unsupported tensors.

| Scan result | Action |
|---|---|
| Complete, `zero_scale` and `nan_scale` both zero | Keep the default fast path. |
| Code 0 present | Inspect `zero_scale_nonzero_weight` and test the exact build before claiming parity. |
| Code 255 present | Investigate the checkpoint and packing before deployment. The exact decoder returns NaN. |
| Missing shards or uncertain coverage | Mark the result inconclusive and finish the scan. |

Record the checkpoint revision and scan counts. Repeat after changing
weights or repacking scales.

### Instruction probe

The instruction probe isolates the
conversion and memory I/O. NVRTC 12.9 SM80 produced 17 instructions through
EXIT for both stock and default, versus 30 for exact. These are static
counts for this probe, not full-kernel costs or a throughput estimate.
