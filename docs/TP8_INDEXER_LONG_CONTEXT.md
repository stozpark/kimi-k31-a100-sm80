# Exact TP8 DSA decode workload partition (experimental)

Base: `71e97577c2d822fe0a1f2a3aede91a4b8ac03f73`. Candidate deployment
remains blocked. Reported build and CPU tests succeeded; the first GPU
A/A order gate failed. See the reported results below.

## Modes and original design

K3.1's replicated 32x128 FP8 indexer scans all live keys on each TP rank.
For Spec4 (5 verification rows), 24 layers, 1,048,576 tokens, 132 bytes/key,
the logical key reads along the serial PP path are 15.46875 GiB/rank per
cycle, before cache reuse. These are not measured HBM bytes.

- `--tp-indexer-shard rows` (preferred): one complete verification row
  per TP rank; each active rank scans at most 3.09375 GiB along the path.
  Use the stock scorer and stock top-k with the original total row count,
  zero lengths for unowned rows, then gather only the ordered int32 IDs.
  The revised scorer writes directly into the owner row; no intermediate
  4 MiB allocation/copy at 1M.
- `--tp-indexer-shard rows-compact` (new alternative): one score row and
  one output row per owner. Same complete scan and stock top-k, but launches
  the one-row selection geometry rather than the 5-row geometry. Reduces
  the active score allocation from 20 MiB to 4 MiB at 1M. The different
  persistent_topk CTA/smem geometry may help or hurt; separate gate required.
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
All modes preserve the KV layout; none is intended to increase KV capacity or reduce prefill.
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
The original strict gate includes exact ordered IDs. The explicit
`--exact-set` policy below is an alternative component gate reflecting
observed stock nondeterminism, not approval for production deployment.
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

## Revised implementation and theory-first qualification

The existing rows implementation allocated a complete 5-row matrix plus
one scored row, then copied the scored row into it. It now writes directly
into the owner slice using an optional contiguous FP32 output argument on
the existing MQA kernel. No change to the kernel body or dot/reduction
arithmetic. Compact mode also removes the four dummy score rows and
length/ID assembly. Default off and original ordered gate remain unchanged.

Exact mathematical condition: if the replicated Q, K, weights and effective
causal lengths match, each full-row scorer computes the same score for every
visible token. Exact top-k over that row returns the same selected set if the
cutoff is unique. Existing persistent_topk atomic emission can reorder IDs
even at a unique cutoff; a boundary tie can change the selected set.
Same set does not imply bitwise sparse MLA: order affects its floating-point
online softmax and BF16 probability multiplication. Never certify final
quality from indexer selection alone.

For A100 SXM80, dense BF16 312 TFLOPS, HBM 2039 GB/s (NVIDIA A100 product
specifications), 5 verification rows, 32x128 indexer heads, 132 bytes/key,
L=1048576:
- Logical reads per layer 660 MiB -> 132 MiB; arithmetic 42.95 -> 8.59 GFLOPs.
- No-reuse, peak-bandwidth equivalent removed traffic: 271.5 us/layer.
  At 32K this is only 8.5 us. These are not measured HBM bytes or bounds on
  speedup; L2 sharing, dequantization, tile occupancy, exact selection and
  NCCL all-gather determine realized time. At 32K, cache reuse can be strong.
- Direct output eliminates 4 MiB read + 4 MiB write traffic and a copy launch
  in the previous rows mode, not a 5x end-to-end gain. Compact further
  removes unused allocation; dummy rows were already zero-length, so
  top-k arithmetic is not reduced 5x again.
- Compact changes upstream 5-row 48 KiB smem cap to <=4-row 35968 B cap
  (1024 threads/CTA); the 1M row may span MORE CTAs and hit the large-row
  fallback. It is deliberately a separate opt-in, not a guaranteed winner.
- All-gather per rank sends 8192 B and receives 65536 B including its own
  contribution. No inter-node communication introduced for node-local TP8.

Use measured 31.4-31.8 tok/s (central 31.6) rather than speculative 20.7.
With actual measured mean committed tokens per cycle A, actual active DSA
layer count N, and net per-layer saving d_us:
new_tps = 1000 / (1000/baseline_tps - N*d_us/(1000*A)).
At A=1.35, N=24, 35/40/50 tok/s requires respectively 173/374/655 us
net saving per layer. These are targets, not predictions. A is not known
from the user logs; use profile_bench.py's actual acceptance counters.
The reported 1M cap does not establish actual context of the timing.
Do not claim a 1M speedup without matched actual length and workload.

### Low-cost component gate (no checkpoint)

Build the revised candidate in the existing patched environment first.
Only one 8-GPU node is needed. First run rows (direct-write) and only
if useful compare rows-compact; skip full-model startup until measured
net saving is meaningful. The explicit exact-set gate is:
```bash
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
  --mode rows --lengths 32768 1048576 --context-cap 1048576 \
  --rows 5 --layouts native2d --exact-set --check-mla --aa-repeats 2
```
Then compare `--mode rows-compact` with the same flags. Use real
`--page-size`, `--page-stride-extra`, `--mla-heads` when known. The tests
now exercise 4D/strided page layout, direct score output, bitwise scores,
independent exact score cutoff, duplicate/range checks, exact selected
set, TP-rank agreement (ordered candidate IDs for row modes), replay
across changed metadata and short-capture to long-replay. The synthetic
sparse MLA A/A versus A/B check uses the upstream BF16 reference tolerance
and an exact same-set canonical-order control. It is not whole-model parity.

Order-only stock A/A differences are expected and logged, not a reason to
repeat strict ordered A/A. Nonidentical selected sets, even legitimate
boundary ties, remain a blocker under this conservative exact-set gate;
run --ties separately as stress. Diagnostic mode still exits nonzero.
Component success explicitly reports PENDING_FULL_MODEL_QUALITY.
To qualify production, compare matched real prompts/actual lengths,
target logits, greedy output and DSpark acceptance against stock A/A
variability and confirm throughput after communication. Keep default off.
