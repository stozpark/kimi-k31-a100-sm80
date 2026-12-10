# Exact TP8 DSA decode workload partition (experimental)

Base: `71e97577c2d822fe0a1f2a3aede91a4b8ac03f73`. Candidate deployment
remains blocked. Reported build and CPU tests succeeded; the first GPU
A/A order gate failed. See the reported results below.

## Why two modes

K3.1's replicated 32x128 FP8 indexer scans all live keys on each TP rank.
For Spec4 (5 verification rows), 24 layers, 1,048,576 tokens, 132 bytes/key,
the logical key reads along the serial PP path are 15.46875 GiB/rank per
cycle, before cache reuse. These are not measured HBM bytes.

- `--tp-indexer-shard rows` (preferred): one complete verification row
  per TP rank; each active rank scans at most 3.09375 GiB along the path.
  Use the stock scorer and stock top-k with the original total row count,
  zero lengths for unowned rows, then gather only the ordered int32 IDs.
  8 KiB per rank send and 64 KiB total receive allocation per layer for K=2048.
  For one row, use the stock path. No extra quantization or context truncation.
- `--tp-indexer-shard context` (correctness-first reference): each rank
  scans a contiguous, cache-page/64-token-aligned slice of every query.
  Gather FP32 scores and reassemble original global columns before invoking
  exactly the existing full-shape top-k. No local candidate pruning or altered
  tie convention. Logical key reads approximately 1.93 GiB along the path
  at 1M, but the all-gather/reassembly of 20 MiB of scores per DSA layer can
  erase that gain. Even a short prompt exchanges full configured-width scores.
  Do not deploy this mode unless the component benchmark proves a net gain.

The rows mode avoids the expensive score merge and is the first candidate.
Both preserve the KV layout; neither increases KV capacity or reduces prefill.
No DCP, FP4 indexer, mixed/padded batches, batch-invariant mode, or pairing.
Both use the same model weights and BF16 MLA cache. Flags must be identical
on all ranks; startup verifies the TP group and mode. The default remains off.
Static shape-based dispatch is necessary for CUDA graph replay; do not add a
host-length threshold to the captured path. The launcher accepts up to 0.97
memory utilization at user discretion; it is not a stability guarantee.
Startup plan reuse is disabled and graph memory profiling enabled when sharding.

## Qualification: no full model startup until the component is worth it

On CPU, in the repo:

```bash
python tests/test_tp_indexer_contract.py
```

Inside the patched runtime on **one eight-A100 node**, with no model weights:

```bash
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py --mode rows --lengths 32768 262144 1048576 --rows 5 --ties
```

Then test 3/4 rows and native1d, page permutations and short contexts as needed.
Context mode is a reference/alternative, not the first production candidate.
The tests include exact FP32 live scores, stock A/A, exact ordered IDs,
CUDA graph replay with changed lengths/pages and timing of the complete
indexer+collective. Stock top-k can itself be nondeterministic at ties or
atomic emission order; a strict failure is a blocker, not permission to
silently relax the gate. Set equality is logged for diagnosis only.
Also compare the entire target model's outputs/logprobs, DSpark acceptance,
sampling and long-context retrieval/coding behavior against the same
baseline at the same actual context and model/draft revisions. A component
pass is not a proof of generation parity.

### 2026-12-10: reported results and diagnostic-only mode

Reported candidate build succeeded and CPU contract 4/4 passed. First GPU
case (32,768 tokens, rows=5, native2d) failed at stock A/A: equal set,
unequal order. The original zero-tolerance live-score check was reached
before the failure; this did not test score bit patterns. Candidate full
top-k, graph replay, and timing were not reached. Strict deployment gate
is unchanged. No change to the runtime implementation or default backend.

Reported production baseline: marlin-qdq-50-sm80, TP8 PP4, partition
24,23,23,23, spec4, static PP off, max_model_len=1048576,
max_num_seqs=1, max_num_batched_tokens=4096, util=0.96, BF16 MLA,
FP32 KDA state, text-only, prefix caching disabled, graph decode.
KV pool 24.64/24.91/24.70/21.64 GiB by PP stage; reported scheduler
capacity 2,409,732 tokens (2.30x max length). This establishes startup
capacity, not that throughput was measured after filling the cache to 1M.
Reported 31.8/31.4 tok/s baseline supersedes earlier 20.7 speculation for
the reported workload; actual input lengths and acceptance need recording.
Do not raise util or repartition PP solely for this optimization.

To determine whether further work is worthwhile, first run only the
diagnostic rows test on one 8-GPU node. No runtime rebuild is needed if the
installed candidate is the original 5468de9 implementation.

```bash
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
  --mode rows --lengths 32768 1048576 --context-cap 1048576 \
  --rows 5 --layouts native2d --aa-repeats 3 --diagnose-order
```

Use the actual packed page size with --page-size if known (default 64).
Do not start with --ties: true cutoff-tie set failures can block the speed
diagnostic; run the tie stress test separately before any quality decision.
The diagnostic records bitwise scores, stock rank agreement, A/A and A/B
set/order, independent exact cutoff (torch.topk outside timed code), graph
replay with changed metadata, and timing with the original metadata restored.
An order-only difference may continue; score/set/cutoff failures still abort.
Diagnostic mode exits nonzero even if all its measurements succeed, and
must never be used as a deployment approval. Default strict mode still
requires ordered equality. The next quality design decision must account
for stock nondeterminism and downstream sparse MLA floating-point order.

Use N_DSA x (stock_us - candidate_us) as a critical-path cycle proxy,
with actual DSA layer count and profile-specific acceptance. The script's
24-layer estimate is illustrative; scale it by actual active layers.
For a measured 31.4-31.8 tok/s baseline at matched actual context, a 35 tok/s
target needs roughly 3.9-4.4 ms per cycle savings if acceptance is 1.35
(approximately 162-193 us per layer for N_DSA=23-24).
For short contexts, do not accept a material regression. If the component
cannot reach a worthwhile saving, skip the 32-GPU A/B.

## Target launch (only after gates)

Use existing target_profiles.py, model/draft paths, head, rank, interface,
and all existing serving/security flags. Add:

```bash
--profile spec4-marlin-qdq --layout 4n-tp8-pp4 \
  --pp-layers 24,23,23,23 --pp-static off --seqs 1 --text-only \
  --context 1048576 --mem 0.96 --batch-tokens 4096 --tp-indexer-shard rows
```

Rollback: remove the new flag (or set `--tp-indexer-shard off`).
No stable branch or default numerical path has been changed.
