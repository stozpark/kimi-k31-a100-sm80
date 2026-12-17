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
   PASS is not evidence of model parity. Use the stock-relative quality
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
changes against stock A/A. Paired guarded dispatch
continues to fall back to dense until the GPU audit passes.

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
