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

## Strict mathematical-equivalence audit (2026-12-10)

User requirement: preserve the mathematical operator and all original precision
boundaries. The existing rows/rows-compact modes are **diagnostic only** until
rank replication and tie handling are qualified. The new `rows-guarded` mode
addresses a gap: a top-k score tie is not merely a rounding/order difference
if the corresponding V vectors differ. Rank-local stock can choose a different
valid tied set, so broadcasting one owner's arbitrary tied set is not safe.

### Guarded rows

Each owner obtains a complete FP32 score row and stock top-k. Check distinct,
in-range IDs, correct count, no NaN, and exactly K live scores >= the smallest
selected score. For lengths <= K, all live IDs must be present. The condition
proves the selected set is uniquely exact. Append one fallback bit plus three
padding words to the existing collective payload (8192 -> 8208 bytes/rank).
If any row lacks the certificate, every rank runs the original full-shape
stock scorer/selector with the original lengths. Otherwise the fallback runs
with zero device lengths (no KV scan), and the gathered unique IDs are used.
The decision is a device scalar, not a Python branch or captured host length.
The additional kernels and allocations cost time; no speed claim before GPU
measurement. Same-set order may still change floating-point reduction. Stock
itself has no unique tie outcome: fallback preserves its selection operator,
not bitwise equality to some previous random execution. Replicated cache/query
and score equivalence must still be tested with real model tensors.

Optional `--mqa-direct-bf16` constructs BF16 bits directly from the original
E4M3FN bytes on the owner's unpaired MQA scan. Every finite value, subnormal
and signed zero is exactly representable; NaNs remain NaNs. The original
FP32 score dot/activation/weight/scale arithmetic and BF16 Tensor Core
operands are unchanged. The fallback retains the original FP8 decoder.
This is not a new quantizer or a lower-precision computation.

### Upstream cross-check

- [#70416](https://github.com/vllm-project/vllm/issues/70416) tracks DSA exactness and long-context optimization.
- [#55122](https://github.com/vllm-project/vllm/pull/55122) and [#67044](https://github.com/vllm-project/vllm/pull/67044) confirm atomic emission/tie nondeterminism. Canonicalizing ties would change the legacy choice on some inputs; do not silently enable it.
- [#51782](https://github.com/vllm-project/vllm/issues/51782) reported actual candidate overflow. Pinned persistent_topk.cuh already invokes exact_topk_rescan_cold and recover_medium, and includes overflow recovery; verify against the independent oracle, not assumed fixed for all shapes.
- [#65737](https://github.com/vllm-project/vllm/pull/65737): 32-bit row offsets; 5 x 1M = 5,242,880 elements, safely below the overflow bound in our C1 configuration.
- [#67621](https://github.com/vllm-project/vllm/pull/67621): per_row padded radix IDs. Restrict sharding to auto/persistent; per_row retains unmodified stock dispatch.
- [#69694](https://github.com/vllm-project/vllm/pull/69694) and [#69717](https://github.com/vllm-project/vllm/pull/69717): same-layer overlap and local top-k/global merge. The latter reports gains on VR200; do not transfer its performance to A100. Cluster/TMA kernels are not SM80 kernels. Overlapping a spin-wait persistent_topk with other work may violate residency assumptions; do not add unqualified stream concurrency.
- [#66040](https://github.com/vllm-project/vllm/pull/66040): FP32-state KDA verify fusion on SM10x; not directly portable. No TF32 truncation or FP32 state downcast added here.
- [#52532](https://github.com/vllm-project/vllm/pull/52532): Marlin expert grouping order affects reduction tree; our optional small-route align uses unique (expert, route) integer keys, so canonical within each expert. Existing default Marlin GEMM and QDQ unchanged.
- [#72512](https://github.com/vllm-project/vllm/pull/72512) masks only live candidate ranges; our K3.1 DSA uses no candidate_blocks, so that patch is not a direct decode improvement.

Public K3.1-Pro config lists 24 DSA layers (4,8,...,92,93), 96 heads, 32 indexer heads, 128 head dim, K=2048. With TP8 the main MLA test should use 12 heads and qk scale based on 128+64, not latent 576. Confirm local config. User's actual 31.4–31.8 tok/s and acceptance counters remain the basis for any estimate; no measured 1M-context speedup claimed.

### Qualification

```bash
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \\
  --mode rows-guarded --lengths 32768 1048576 --context-cap 1048576 \\
  --rows 5 --layouts native2d --exact-set --check-mla
```

Compare with the same command plus `--direct-bf16`. Guarded tests use power-of-two
key scales, actual TP8 MLA heads, independent exact score/cutoff checks,
forced ties in the same captured graph, restored input replay and length growth.
With ambiguous rows a different tied set is permitted only under the original
stock fallback. Verify unique rows still match. The test records fallback state
and never declares deployment approval. Keep PP4/TP8, 24,23,23,23, util=.96,
Spec4, original weight/KV/state formats. Default off. CPU tests check certificate
logic and all 256 codec byte patterns; physical GPU compile/benchmark required.

### Independent exact-codec candidate (2026-12-10)

Prefer qualifying the rank-local codec first. It requires neither identical
replicas across ranks nor an additional collective. With the original launch
configuration use `--tp-indexer-shard off --mqa-direct-bf16`. The software
FP8-to-BF16 decode changes only; original rank-local stock Top-k, weights,
scales, and FP32 dot/reduction stay in place. Unpaired SM80 only. The startup
plan is invalidated and graph memory re-profiled. GPU exact-score qualification:

```sh
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
  --mode codec --lengths 32768 1048576 --context-cap 1048576 \
  --rows 5 --layouts native2d --exact-set --check-mla
```

Compare to guarded rows using the command above, then optionally use
`--direct-bf16` with guarded rows. Do not infer gain from algebraic exactness.
The CPU codebook check covers 254 finite byte encodings bit-for-bit and both
NaN encodings by classification. CUDA compilation and measured gain still
require the target machine. Rank-local codec retains stock boundary-tie
semantics; the component oracle verifies exact values even when stock chooses
different tied IDs. Guarded rows are conditional on actual replicated Q/K
and score equivalence, not established by synthetic inputs alone.


### 2026-12-11: certified context merge and experimental fused implementation

On `optimization/exact-context-merge-sm80`, `--tp-indexer-shard context-merge`
exchanges only local FP32 scores and global IDs, instead of the full score
matrix. A second small collective proves the unique global cutoff:
exactly K live scores >= pivot, no live NaN, K distinct in-range selected
IDs with actual scores >= pivot, and rank-consistent lengths/cutoff.
Any rejection reuses original rank-local stock score and Top-k. This proof
requires identical replicated indexer inputs/score semantics across ranks;
synthetic tests do not establish this assumption for the real checkpoint.

`--tp-indexer-shard context-merge-fused` is an independent, default-off
candidate, with the same scorer, native local selector and stock fallback.
It replaces PyTorch candidate packing, full candidate argsort, live-mask
certificate and consensus with SM80 Triton kernels and native int64 topk.
IEEE FP32 bit ordering is reversible for all non-NaN encodings except
signed zeros, which are numerically equal and canonicalized in comparison
keys only. Original score bits remain unchanged in the exchange. Valid
score order occupies the high 32 bits and unique candidate-slot precedence
the low 14 bits for TP8/K2048; no score quantization or approximate search.
The tentative tie order cannot authorize an ambiguous real cutoff.
The tiled scan independently checks actual selected scores, using integer
IEEE comparison to cover signed zeros, subnormals and infinities exactly.
NaN forces fallback. Stock paths and KDA/MoE/KV precision are unchanged.

At 1,048,576 context, TP8, five verification rows, K=2048:
- full-score gather receive buffer: 20 MiB; candidate packet receive buffer:
  640 KiB; certificate receive buffer: 1,280 bytes.
- local score matrix: 2.5 MiB per rank; full fallback matrix is still
  provisioned. No guaranteed KV-capacity gain.
- scan scratch: 5 x 32 x 3 int32 = 1,920 bytes, without a full-width
  materialized live mask; integer merge keys: 640 KiB. These are individual
  buffer sizes, not measured peak allocation or latency.
- native int64 topk and Triton ID sort can cost more than the reference
  for some shapes. The graph-safe stock fallback still launches on the
  fast path with zero live lengths. Two collective calls remain.

CPU tests (run on the local reference copies, verified against GitHub
blob SHAs): 15/15 pass including 100,000 random FP32 bit patterns, signed
zero/subnormal/Inf/NaN, ties, corrupted candidates and 1M score shapes.
This does NOT establish Triton compilation or GPU equivalence. Run in
the installed patched runtime:

```sh
python -m unittest discover -s tests -p 'test_sm80_context_merge*.py' -v
python tests/gpu_sm80_context_merge_fused.py
for mode in context-merge context-merge-fused; do
  torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
    --mode "$mode" --lengths 32768 262144 1048576 --context-cap 1048576 \
    --rows 5 --layouts native2d --exact-set --check-mla --require-fast-path
done
```

First require single-SM80 primitive/IEEE and same-graph replay success;
then TP8 score bitwise equality, exact selection, stock fallback on true
ties and timing at matched live lengths. `--require-fast-path` rejects
conservative fallback on unique synthetic rows; timing reports
`timed_stock_fallback`. If any gate fails, do not deploy. Test rows 1/3/4/5,
native1d/native2d/flat, changed pages and real-model replicated inputs
before full-model A/B. Keep the reported PP4/TP8 stable configuration and
original precision; only enable the new flag after gates and net gain.

### Live-length balanced context merge (2026-12-11)

New opt-in mode: `--tp-indexer-shard context-merge-balanced`. The prior
fixed partition uses the configured context cap, not the live length. With
a 1M cap and 32K live context, only the first rank scores live keys.
The balanced mode computes the maximum effective causal length on-device,
then rounds ceil(length / TP) up to lcm(page_size, 64). Every rank receives
a contiguous, non-overlapping page/tile-aligned interval. Causal lengths
are clipped independently per verification row. Local page IDs come from
the original logical table, including invalid and permuted entries.
The existing FP32 scorer operates on the local table and 2D effective
lengths; the existing fused merge receives global token IDs and original
score bits. The independent certificate translates selected IDs back to
local coordinates and restores global row lengths before consensus.
Any rejected certificate uses the original rank-local stock path.

Buffer sizes remain fixed at configured capacity. No host length reads,
new quantization, score-formula change, candidate-budget change, or KV
cache partition is introduced. This does not reduce the provisioned KV
or scratch capacity, and it adds page-table gather/ID translation kernels.
No actual speedup or GPU compilation is claimed. Rank-identical Q/K,
weights and logical metadata/score semantics remain necessary.

For page size 64, TP8, 1M cap, maximum live row:
| Live context | Fixed largest shard | Balanced largest shard |
|---|---:|---:|
| 32,768 | 32,768 | 4,096 |
| 262,144 | 131,072 | 32,768 |
| 1,048,576 | 131,072 | 131,072 |

These are token counts, not measured latency. On a 1M cap, candidate
exchange and fallback launch geometry remain the same as fused mode.

CPU partition helper and six contract tests were executed with
PyTorch 2.10.0+cpu, all six passed. GitHub source/test blobs match the
executed copies (044cf36ed265cd906577ebd2513503bbcb8f4e23 and
43bc126830ecbc222c5d428d4eacd897c54ef8fb respectively).
Tests cover multiple page sizes, permuted/strided page tables,
zero lengths, padding, ID/score-bit preservation, and 32K-to-1M growth.
This is not a GPU or full-model test.

Run in the patched runtime on one 8x A100 node:

```sh
python -m unittest discover -s tests -p 'test_sm80_context_balance.py' -v
python tests/gpu_sm80_context_merge_fused.py
for mode in context-merge-fused context-merge-balanced; do
  torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
    --mode "$mode" --lengths 32768 262144 1048576 --context-cap 1048576 \
    --rows 5 --layouts native1d native2d flat \
    --exact-set --check-mla --require-fast-path
done
```

The balanced GPU score oracle independently checks full live coverage and
every gathered local score against each rank's own full stock scorer,
including changed metadata and growth. Run rows 1/3/4 separately as well.
Synthetic TP8 success does not establish checkpoint-level equivalence.
Do not enable on production unless GPU gates, real-model equivalence,
and end-to-end net throughput gains pass. Keep stable launch unchanged.

### Offset-based balanced context merge (2026-12-11)

New experimental, default-off mode:
`--tp-indexer-shard context-merge-balanced-offset`.

The previous balanced path materializes a sliced page table and translates
candidate IDs with separate PyTorch operations. The offset path replaces
these with one Triton planning launch and direct logical addressing.
It computes global causal lengths, rank start and local effective lengths
on-device. The scorer reads the original block table at
`logical_page = start // page_size + local_position // page_size`;
the intra-page offset is unchanged since start is page-aligned.
FP8 decode, BF16 dot inputs, FP32 dot/reduction/scale arithmetic, invalid
physical page masking and output precision are unchanged. Existing
unpaired scorer calls without an offset retain the static specialization.

Candidate pack and certificate scan read the device offset and effective
local lengths directly. Their payload contains the same global token IDs
and original FP32 bits; the certificate retains global lengths.
The same exact cutoff, selected-ID validation and rank-local stock fallback
are used. No new quantization or candidate pruning is introduced.
The static score width and full fallback allocation remain; no KV capacity
or end-to-end throughput gain is claimed.

The CPU arithmetic contract ran 5/5 tests successfully. The executed
test file has Git blob SHA fa9ebb130ac032a93c7984e7e7c7515bc1e39e16,
identical to the committed file. These are reference-arithmetic tests,
not execution of the new Triton code. There is no CUDA/Triton execution
environment in this development session.

Qualification, in the patched SM80 runtime:

```sh
python -m unittest discover -s tests -p 'test_sm80_context_offset_contract.py' -v
python tests/gpu_sm80_context_offset.py
for mode in context-merge-balanced context-merge-balanced-offset; do
  torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_tp_indexer.py \
    --mode "$mode" --lengths 32768 262144 1048576 --context-cap 1048576 \
    --rows 5 --layouts native1d native2d flat \
    --exact-set --check-mla --require-fast-path
done
```

The single-GPU test compares the actual old and new score/pack/certificate
kernels, including strided page tables, packed page stride, invalid request
indices and graph replays across changing lengths and page IDs. These GPU
tests are implemented but have not run here.

Use the same checkpoint and stable serving parameters for the real-model
shadow run, adding `--tp-indexer-shard context-merge-balanced-offset
--tp-indexer-audit --graph eager`. Audit returns stock indices on successful
observations. Only supported decode calls reach this audit, so inspect
coverage of actual layers, row counts, context lengths and tie cases;
absence of failures without coverage is not qualification. Audit timings
are not production timings. Do not deploy without passing both synthetic
GPU gates and real-model audit followed by full-model end-to-end A/B
quality and performance tests.

### Prefill query-row sharding (2026-12-11)

Independent, default-off options: `--prefill-shard shadow` (requires
`--graph eager`) and `--prefill-shard guarded`. This is NOT a change to
decode sharding. The new path runs only in the existing SM80 FP32
Triton scorer branch, for pure eager prefill, replicated FP8 keys,
C1 TP8 PP3/4, PCP=DCP=1, no EP or candidate filtering, supported
query/output shapes and prefill selector. Unsupported windows remain
on the original path.

For each eligible dense-logits window, partition complete query rows
among the eight node-local TP ranks. Each owner evaluates the full
original causal key range, with the existing FP8/BF16/FP32 scorer and
native prefill Top-2048 selector. Gather only int32 IDs and one guard
flag per row (plus three padding words). No new quantization or
candidate pruning. Partitioning changes launch geometry, not the
per-tile score expression.

The batched certificate checks the selected IDs, original FP32 cutoff,
all live scores, NaNs and exact boundary uniqueness using IEEE bit
ordering. Any rejected row forces rank-local stock recomputation of
the entire original window on all ranks. This deliberately conservative
fallback can erase speed gains if ties are frequent. The eager guard
uses a host synchronization per window. Existing causal metadata and
replicated Q/K/weights/score semantics are necessary assumptions.

Shadow computes actual owner and full rank-local stock scores, compares
all live score bytes across ranks and owner versus stock, independently
checks selected sets and tie protection, and returns ONLY the original
stock indices on success. An audit mismatch raises rather than silently
accepting candidate output. Only observed eligible windows are audited;
absence of an audit failure without coverage is not qualification.

CPU control-flow tests ran 8/8 on PyTorch 2.10.0+cpu. Source and test
Git blobs match the executed copies:
3b3d777e0d3939cc19a849a2aa4defb6ea426fe9 and
c8e5de88d98df29c5cad51543b324d44a5daa7bb.
Scorer, Triton certificate and collectives were mocked; no GPU
execution, model parity or actual speedup is claimed.

Qualification on one TP8 A100 node in the patched runtime:

```sh
python -m unittest discover -s tests -p test_sm80_prefill_shard.py -v
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 32 33 128 --widths 32768 262144 --shadow --ties
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 32 128 --widths 1048576 --shadow --ties
```

Then run real-model long-prompt shadow qualification on the same
checkpoint and serving parameters, with `--prefill-shard shadow
--graph eager`, before considering guarded mode. Compare baseline and
guarded with identical prompts, full model logits, sparse-MLA outputs,
greedy tokens and KDA/cache state, followed by end-to-end TTFT and
prefill throughput. Record window coverage and fallback rate; short
or mixed windows may intentionally bypass the path. Numerical
roundoff/order policy must be set before examining results. The
profiling reserve is conservative and may reduce available KV capacity;
recheck 1M startup and memory budgets. Keep stable launch unchanged.

### Selective prefill fallback and direct E4M3FN conversion (2026-12-11)

Two independent experimental additions:
- `--prefill-shard shadow-rows` (eager, returns full-window stock only)
  and `--prefill-shard guarded-rows` (candidate plus selective repair).
- `--prefill-direct-bf16` (requires a non-off prefill sharding mode).
  Direct codec is applied only to the owner candidate scorer. Stock
  reference and repair always use the original codec.

Legacy off/shadow/guarded modes remain available. The row modes support
8..12288 rows instead of 32..12288. The gathered flag vector is read
once on the host; consecutive rejected rows become contiguous original
query/weight/causal-metadata slices. All TP ranks repair those same rows
with the existing native prefill scorer and selector, without gathering
FP8 query tensors or changing the key range. If there are more than
eight disjoint repair runs, use the original full window instead of
launching many small repairs. Eight is a provisional launch-overhead
heuristic, not a measured optimum. No new pruning or quantization.

For an equal-length 128-row window with one rejected row, TP8 has 16
owner rows per rank. Legacy guarded computes 16+128 rows; selective
computes 16+1. This is a score-work comparison, not measured latency.
With many fragmented rejected rows the original full fallback remains.

The native selector is not necessarily deterministic at a cutoff tie.
Calling the same native selector on a smaller slice does not prove
identical selected IDs. The new shadow checks all repaired score bits
and exact repaired sets against full-window stock, INCLUDING tied rows.
It raises on a differing tied set. It never returns candidate or repair
indices. The GPU test also requires stock A/A exact set parity before
qualifying selective mode; if A/A or repair parity fails, leave selective
mode disabled. Do not interpret an alternative valid tied set as a
roundoff-only difference. A passing audit is observed evidence, not a
universal proof for unseen inputs.

The existing exact byte mapping in the decode scorer is reused in the
prefill scorer for both Q and K. It preserves signed zero, all finite
E4M3FN values in BF16 and NaN classification; no FP32 intermediate
conversion is needed. Dot, ReLU, weights, head reduction and scale
remain unchanged in source. Triton may generate a different instruction
schedule; GPU FP32 bitwise qualification remains mandatory.

Executed CPU tests: 12/12 with PyTorch 2.10.0+cpu. Runtime module and test
Git blobs match the executed copies (3c85b94828e1f80c2af4a1904302bca699c98cbd
and f35693019af48eabac7ed23c8dd8dbb61dfe1f09).
The tests exercise selective dispatch, padding/empty owners, remote
flags, fragmented fallback, strict tie rejection, injected one-bit
differences and all 256 FP8 encodings (254 finite BF16 bit matches and
two NaNs). CUDA scorer, selector, certificate and TP are mocked in CPU
tests; codec test evaluates the arithmetic reference, not Triton.
The audit releases local scores before allocating repair scores;
the conservative shadow profiling reserve remains. Actual GPU peak
memory, compiled kernels, 1M startup and performance are unverified.

In the patched A100 runtime:

```sh
python -m unittest discover -s tests -p test_sm80_prefill_selective.py -v
# Separate codec and selective experiments first.
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 32 128 --widths 32768 262144 1048576 --shadow --direct-bf16
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 8 9 32 128 --widths 32768 262144 1048576 --shadow --selective --ties
# Combined only after both separate component gates.
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 8 32 128 --widths 32768 262144 1048576 --shadow --selective --direct-bf16 --ties
```

Real model: use the unchanged checkpoint and stable launch parameters,
first `--graph eager --prefill-shard shadow-rows`, then separately
add `--prefill-direct-bf16`. Examine actual layer/window coverage,
recomputed_rows, fallback_runs, repair_score_bits and repair_exact_set
in the audit. Do not use guarded-rows for production until synthetic,
real-model strict parity and end-to-end TTFT/quality/memory gates pass.

### Paired prefill Key Tile reuse (2026-12-11)

New default-off option: `--prefill-key-reuse`, requiring an explicit
non-off prefill sharding mode. It affects the owner candidate only;
the stock reference and selective/full-window repair use the original
unpaired scorer. It can be tested with or without
`--prefill-direct-bf16`. One owner row still uses the unpaired scorer.

The pair kernel groups adjacent rows within an owner partition. Only
when their original causal key start indices match does it load and
decode the union of the two live key ranges once per tile. Each row
still performs its own 32x128 by 128x64 BF16 dot with FP32 accumulation,
ReLU, head weights, 32-head reduction and FP32 scale multiplication.
No concatenation of query heads, no new quantization, no change to the
FP32 output layout, no pruning. Distinct key starts are evaluated in
independent loops. The odd final row uses a valid pointer for the
unused partner, with its partner length set to zero; no partner stores.
Each row preserves its own causal length and stock final-tile padding.
The altered launch geometry and compiler scheduling may change
roundoff; bitwise GPU score qualification is mandatory.

For two equal-length 1M rows with the same valid start, logical
key/scale reads fall from 264 MiB to 132 MiB (128+4 bytes per key).
This is not actual HBM traffic, which depends on caches, and dot
arithmetic is unchanged. Holding two queries and the shared tile may
increase register pressure or reduce occupancy; no speed gain is
assumed until measured. For two distinct starts or an odd unpaired row
there is no sharing. Shadow audit reports reused_pairs and
shared_live_keys (logical overlap) across the actual owner partitions.
Check coverage, not merely the requested flag.

CPU reference contracts: 6/6 executed successfully. Committed test
blob 19b21df366e3247cba4f98072b4ab4aa03359d6f matches the local
executed test. It compares a paired address/store enumeration against
independent stock enumeration for random ragged ranges, invalid keys,
empty rows, uneven widths/splits, odd rows, and an exact integer-valued
BF16-input numeric example. These tests are not execution of the
Triton implementation. GPU compilation and actual latency remain
unverified in this development session.

On one A100 in the patched runtime:

```sh
python -m unittest discover -s tests -p test_sm80_prefill_key_reuse.py -v
python tests/gpu_sm80_prefill_key_reuse.py
python tests/gpu_sm80_prefill_key_reuse.py --direct-bf16
```

The GPU test compares all defined FP32 output bits, including padding
in the last live tile, strided inputs, differing starts and odd rows.
A poison-buffer direct launch checks unwritten tail locations.
Separate same-codec timing isolates key reuse from direct conversion.

Then TP8 synthetic and full-model shadow qualification:

```sh
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 16 24 32 128 --widths 32768 262144 1048576 --shadow --selective --key-reuse
```

Repeat with `--ties` and independently with `--direct-bf16`.
The strict selective gate requires stock A/A and repaired selected-set
parity; if stock A/A itself differs on ties, do not qualify the mode.
Run the unchanged real model with `--graph eager --prefill-shard
shadow-rows --prefill-key-reuse`, then separately combine the codec.
Observe actual pair coverage, full-score bits and repaired sets.
Guarded deployment requires those gates and end-to-end TTFT,
full-model quality, memory and 1M-context startup tests.

### Bounded-score exact streaming prefill selection (2026-12-11)

New default-off option: `--prefill-score-block {0,8192,16384,32768,65536,131072}`.
A positive value requires `--prefill-shard shadow-rows` or
`guarded-rows`. Only eligible pure eager SM80 prefill windows use this
path. Streaming is active for width >= 4 * block; narrower windows
retain the prior dense owner scorer. The initial 4-block threshold is
a memory heuristic, not a measured crossover. Existing direct BF16
and paired key reuse are independently selectable. The original stock
scorer/selector remains the reference and repair implementation.

This is a staged implementation toward full score/Top-k fusion, not
a single fused scorer-selector kernel. The existing FP32 scorer
evaluates contiguous, 64-token-aligned key intervals with the same
per-tile dot, head reduction, weights and scales. Every live position
is evaluated, with its original causal length and row-local ID.
A Triton pack kernel converts each score's IEEE ordering into an
int64 key containing the exact ordered FP32 bits and the row-local
token ID. Signed zeros compare equal; padding is zero, live NaNs
trigger repair. No score quantization or approximate candidate pruning.

Let m=K+1. Each segment retains its exact top-m distinct positive keys,
then merges them with the running top-m. If a key was discarded in a
segment, at least m keys from that segment outrank it in the same
total order, so it cannot be needed by the final top-m. Induction gives
exact global top-m. The extra element detects ties across the original
numerical K/K+1 cutoff, ignoring the temporary ID tie breaker.
Only a unique cutoff (or a short complete row) is accepted.
Each segment selection AND running merge has an independent full-key
scan and chosen-key certificate: source correspondence, positive count,
number at/above cutoff, ordering and no duplicate positive keys.
Invalid metadata is rejected across the TP group before repair.
Rejected rows follow the pre-existing native rank-local repair path.
This proof assumes the packed scores are the original FP32 scores;
actual GPU score-bit equivalence must be qualified. Stock ties remain
subject to the strict A/A and exact repaired-set shadow gates.

Example: 128 query rows, TP8, width=1,048,576, block=32,768,
16 owner rows per GPU, no fallback. Dense owner FP32 score storage is
64 MiB. One streaming block has 2 MiB FP32 scores and 4 MiB packed
int64 keys (6 MiB combined), plus running frontiers, selector/certificate
temporaries and normal KV/workspace. That is 90.625% less storage for
these two materialized score/key arrays, NOT measured total peak memory
or HBM traffic. Aggregate FP32 score writes remain; packing, per-block
launches, certificates, integer top-k and repeated merges can increase
latency. The current dense window planner and stock fallback memory
reserve remain unchanged; additional provisional packed-key scratch
is reserved. No increased KV capacity or throughput is claimed yet.

CPU tests: 8/8 executed successfully with PyTorch 2.10.0+cpu.
Source/test Git blobs match executed copies
6a9885168f4993fe53a515b186fb4e435c073a44 and
dffa30f0f540bc0b6d607eb22849a323b7c72324. The tests exercise the
actual Python streaming selection and independent CPU certificate with
an injected FP32 score source, cross-block ties, harmless local ties,
signed zeros, subnormals, infinities, NaNs, ragged lengths and invalid
frontiers. CUDA kernels, CUDA int64 top-k, integrated TP and the actual
model are NOT tested here.

Component gates in the patched A100 runtime:

```sh
python -m unittest discover -s tests -p test_sm80_prefill_stream.py -v
python tests/gpu_sm80_prefill_stream.py --block 8192
python tests/gpu_sm80_prefill_stream.py --widths 262144 1048576 --block 32768
# Repeat separately with --direct-bf16 and --key-reuse, then combined.
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 8 16 32 --widths 32768 262144 1048576 --shadow --selective --score-block 8192
```

Repeat TP8 tests with --ties; forced ties must not be accepted as a new
selection rule. The standalone GPU gate compares actual block score
bits to stock, checks live coverage, packing/corruption rejection,
and reports component allocations. Its score-only latency is not a
fair speedup baseline for selection. The TP8 benchmark includes dense
sharding with the same codec/reuse options as the incremental baseline.
Do not enable guarded deployment unless strict shadow, actual model
quality, TTFT and memory gates pass. Real-model qualification uses
`--graph eager --prefill-shard shadow-rows --prefill-score-block 32768`;
inspect streaming=true and streamed_owner_score_bits in logs, not just
the presence of a flag. Shadow retains full stock scores by design
and always returns stock output if the audit succeeds.

Next development target: combine score generation and candidate
extraction in a tile-local kernel without materializing intermediate
FP32/int64 blocks. Keep this bounded exact reference for validation
and do not trade precision or search coverage for memory reduction.

### Fused score/threshold candidate compaction (2026-12-11)

New default-off option: `--prefill-fused-score` with a positive
`--prefill-score-block` and an explicit shadow-rows/guarded-rows mode.
The existing streaming eligibility (width >= 4 blocks, pure eager SM80
prefill) remains. Paired key reuse is intentionally mutually exclusive
with this first implementation; direct BF16 is independently selectable.
The baseline and fallback code remain unchanged.

The first segment seeds a certified exact top-(K+1) frontier using the
previous dense streaming implementation. Thereafter, let T be the
lowest packed key in the current frontier (zero if not full). Every
valid causal key is scored with the same 32x128 by 128x64 BF16 dot,
FP32 accumulation, ReLU, head weights, head reduction and FP32 scale.
The new kernel packs the FP32 score order and original row-local ID
and emits it only when the packed key is greater than T. It does
NOT skip any dot or search position. Packed keys are unique across
segments, and the order is total. If the frontier is full, every
discarded packed key is already dominated by K+1 distinct keys;
otherwise T is zero and all positive valid keys survive. Induction
over segments proves that filtering plus exact checked merges
preserves the global top-(K+1). Comparing its final K/K+1 numerical
score bits (ignoring ID, normalizing signed zero) detects a genuine
cutoff tie. NaNs, integrity failures, and ties trigger native repair.

Each owner segment allocates capacity min(span, max(K+1, span//4)).
Atomic reservation order is irrelevant to the final sorted frontier.
Writes are bounded even on overflow. The kernel records per-tile
live, emitted and NaN counts; the controller checks tile coverage,
counter agreement, candidate count, ID bounds, threshold and ID
uniqueness. If any owner row overflows or fails compaction integrity,
recompute that owner segment with the existing dense streaming scorer.
Integrity failures also mark affected rows for native stock repair.
The 25% capacity is an unmeasured heuristic. A separate top-k and
frontier merge still run; this is score/threshold compaction fusion,
NOT a single all-context score-and-top-k kernel.

Shadow mode observes the actual fused FP32 score buffer and checks
bitwise parity and coverage against full stock scores. It additionally
independently packs the debug scores, verifies the qualifying count
and every emitted score/ID association (including overflow), checks
recomputed segment score bits, and reports per-TP-rank fused_blocks,
overflow_blocks, integrity_blocks, dense_blocks, and audit_ok.
An integrity or score disagreement fails the audit. Shadow always
returns the original native stock indices on success. Guarded mode
does not materialize the dense debug buffer, and bookkeeping alone
cannot establish source-score equivalence: GPU and model qualification
are required before using it.

For 16 owner rows and span 32768, the prior streaming score and key
arrays occupy 2 MiB and 4 MiB respectively. A successful non-seed
compact segment instead has a 1 MiB candidate buffer, 96 KiB tile
statistics and small counters/cutoffs, excluding verification, top-k
and frontier scratch. Seed segments, overflow recovery, and shadow
mode still materialize dense buffers. Existing fallback reserve is
retained and provisional additional verification scratch is reserved.
Do not claim a smaller overall peak, greater KV capacity, reduced
HBM traffic, or higher throughput without measurement. Atomic
reservations, sort/check overhead, one eager host decision per fused
segment, and overflow re-scoring may negate the benefit.

Executed CPU tests: 12/12 new compact controller tests, plus 8/8
previous streaming tests, total 20/20 on PyTorch 2.10.0+cpu.
The exact CPU-tested Git blobs are compact controller
ba22177f5c419c03621fde1f2c68990f631e0b71, streaming reference
6a9885168f4993fe53a515b186fb4e435c073a44, and compact tests
d2d8162e627bd6df25d928981229adaa67373897. A simulated emitter
injects arbitrary reservation order, overflow, missing tiles/keys,
counter errors, duplicate/out-of-range IDs and score-bit corruption.
Tests exercise the actual Python controller and CPU pack/selection
logic, not the Triton kernels. This environment has no CUDA or Triton.

Qualification in the patched runtime:

```sh
PYTHONPATH=overlay python -m unittest discover -s tests -p test_sm80_prefill_compact.py -v
python tests/gpu_sm80_prefill_stream.py --widths 32769 262144 1048576 --block 8192 --fused-score
python tests/gpu_sm80_prefill_stream.py --widths 262144 1048576 --block 32768 --fused-score
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 8 16 32 --widths 32768 262144 1048576 --shadow --selective \
  --score-block 8192 --fused-score
```

Repeat component tests independently with --direct-bf16. The GPU
tests compare actual compact score bits and selection with the prior
streaming reference, force real compact buffer overflow, check
candidate source/count/coverage in audit-on and audit-off execution,
and measure allocation/timing. TP8 tests retain strict stock A/A
and shadow set gates and report incremental latency versus the
same-codec streaming path. Repeat with --ties as a negative/repair
qualification; stock A/A tied-set failure is not a successful
qualification. These GPU tests are implemented but unexecuted here.

Real model: keep the known stable checkpoint and serving parameters,
add `--graph eager --prefill-shard shadow-rows --prefill-score-block
32768 --prefill-fused-score`. Verify actual fused-block coverage,
FP32 score bits, integrity counts, repaired exact sets, and
end-to-end model outputs. Only after those gates pass, compare
guarded TTFT, peak memory, fallback rate and 1M startup against
both dense sharding and unfused streaming. Reject slower variants.

### Rank-local Paged KV prefill (2026-12-11)

Independent, default-off option: `--prefill-paged-kv {off,shadow,guarded}`.
Launcher requires C1 text TP8 PP3/4, no EP/static PP and
`--prefill-shard off`; shadow requires `--graph eager`. The initial
experiment deliberately excludes combining direct-page prefill with TP
query sharding, paired key reuse, streaming or score compaction. The
existing decode configuration may be retained. Startup validates TP
option consensus.

The actual pinned native CUDA gather in
`csrc/cache_kernels.cu` at vLLM commit
a6e87997b5ae45214ec82fc8809ea1ed859579a3 reads key bytes at
physical_page*page_stride + in_page*head_dim and FP32 scale bytes at
physical_page*page_stride + page_size*head_dim + in_page*4 for the
128-dimensional, single-scale FP8 layout. These addresses match the
existing unpaired paged MQA scorer. The new wrapper uses Q shaped
[rows,1,32,128], explicit per-row causal lengths and request index zero.
It forces the original 64-key unpaired kernel even if decode pairing
is enabled; no decode default is changed.

The integration intercepts a chunk BEFORE the native gather. It is
limited to one request, pure eager SM80 prefill, PCP=DCP=1, E4M3FN
keys/queries, FP32 per-token scale and logits, 128-dimensional head
and quant block, 32 query heads, Top-2048, no candidate filter, no
fused native selector, and supported cache/table layout and backend.
All other shapes use the original path. For eligible single-request
metadata, require zero-based cumulative and per-query starts,
valid causal ends, adequate table length and valid physical page IDs
for every live page. Invalid supported metadata raises rather than
passing unsafe page IDs to native gather. Padding outside the live
extent is ignored. No search range, score expression, precision or
native selector algorithm is changed.

Guarded mode stages the candidate IDs for the whole original chunk,
using the existing dense window geometry and per-row certificate.
If any window rejects (ties, malformed IDs, or NaN), return False
without publishing even earlier successful windows. The caller then
executes the original full chunk native gather/scorer/selector path.
This avoids changing the native tie selection geometry. A successful
direct chunk marks the gather scratch stale; a later stock chunk
with skip_kv_gather set must gather again before using scratch.
The existing gather workspace is still allocated/reserved. No KV
capacity increase is claimed.

Shadow obtains the actual native gathered FP8/FP32 buffers and compares
every live paged score bit to the dense scorer. Independently verify
the stock selection and candidate rows accepted by the guard; an
unprotected boundary tie fails shadow. Rejected rows are never deployed
in guarded mode. Shadow publishes only native stock IDs and reports
rows, width, rejected_rows and guarded_chunk_fallback per observing
worker. A different native tie set on repeated stock calls is not
evidence of parity; full model output/attention/KDA-state tests are
still required. Successful shadow observations do not prove universal
GPU score equivalence or replica equality on unseen requests.

At 1,048,576 live tokens, native gather logically copies 132 MiB of
Key+scale payload per call (264 MiB read+write). The direct path
can skip that copy on a successful chunk, but direct addressing in
every query may worsen cache locality, and prior gather buffers can
be reused across query slices. Metadata synchronizations, cutoff
certification and full-chunk fallback add cost. Benchmark actual
native gather plus scoring/selection, not just the gather kernel.
No measured HBM reduction, TTFT gain or improved 1M startup is claimed.

Executed CPU tests: 12/12 with PyTorch 2.10.0+cpu. Exact source/test
Git blobs af4d5956dd078eeaa47e84e68d1d0da161f6dfa3 and
091fcc670510e891fabdafebb5dd05f6b4c11f41. Tests cover padded physical
page strides, permuted addresses and scale bytes, valid/invalid live
page mappings, gather staleness, no-gather guarded dispatch, late
rejection without partial publication, and stock-only shadow including
one-bit mismatch and unprotected ties. GPU scorer, native selector
and certificate are mocked in dispatch tests; address comparison uses
CPU tensors. CUDA is unavailable in the development environment.

Single-A100 component gate in patched runtime:

```sh
python -m unittest discover -s tests -p test_sm80_prefill_paged.py -v
torchrun --standalone --nproc-per-node=1 tests/gpu_sm80_prefill_paged.py \
  --rows 1 5 16 --widths 32768 262144 1048576 --pages 32 64 128
torchrun --standalone --nproc-per-node=1 tests/gpu_sm80_prefill_paged.py \
  --rows 5 16 --widths 32768 262144 --pages 64 --ties
```

The GPU gate uses actual native gather, nonmonotonic physical pages,
padded page strides, partial final pages and invalid padding page IDs.
It checks gathered bytes, live FP32 bits, exact unique selected sets,
forced tie rejection without output publication, and latency with
fallback. This test is implemented but unexecuted here.

Real-model gate: same pinned checkpoint and stable serving parameters,
add `--graph eager --prefill-shard off --prefill-paged-kv shadow`.
Observe actual eligible coverage at all DSA layers, including growing
prefill chunks, skip-gather slices, prefix-cache hits and unsupported
windows. Compare greedy output, final logits, sparse MLA outputs,
KDA/cache states and stock A/A. Only after GPU and real-model quality
gates, compare guarded TTFT, memory and 1M startup with stock. Reject
any regression. The next extension is an independent combined paged
scorer + query sharding/compaction path; avoid doing so before this
component gate passes.

### User-reported paired-prefill A100 component results (2026-12-11)

Reported by the operator, not independently rerun by this development
session. Single-A100 paired scorer: PASS_PAIR_ADDRESS_AND_SCORE_BITS.
TP8 guarded-rows + key reuse: PASS_STRICT_SET. Deployment status:
PENDING_REAL_MODEL. Reported timings in milliseconds, stock -> candidate:

| Score width | 16 rows | 24 rows | 32 rows | 128 rows |
|---|---:|---:|---:|---:|
| 32768 | 0.24 -> 0.69 | 0.31 -> 0.67 | 0.38 -> 0.67 | 1.10 -> 0.68 |
| 262144 | 1.41 -> 0.67 | 1.98 -> 0.98 | 2.52 -> 0.97 | 8.39 -> 1.36 |
| 1048576 | 5.55 -> 1.46 | 6.47 -> 1.62 | 8.34 -> 1.56 | 33.26 -> 3.50 |

The operator also reports about 1.5-1.6x paired-only speedup at 1M,
and one cutoff-tied row in each 256K 24/32/128-row case with strict set
gate passing. These are component timings, not full-model TTFT, and
not evidence for the untested direct codec, streaming, compaction,
paged prefill or PP-overlap variants. The raw logs, repetition
distribution, and tested image/source digest were not provided.

New opt-in `--prefill-long-context-only` selects an initial shape
policy for the isolated paired TP8 row-shard candidate. It permits
16..128 query rows and score width 262144..1048576, inclusive. Other
windows return False to the unchanged stock caller before scoring,
allocation, device synchronization or TP collective. Shadow emits
SKIP_SHAPE_POLICY for a policy bypass. The option is default-off and
requires shadow-rows or guarded-rows with --prefill-key-reuse and no
prefill direct codec, score-block or fused-score option. The startup
configuration check includes this switch on all TP ranks.

This is a conservative interpolation of reported tested shapes,
not an optimal crossover policy. It deliberately forgoes the 1.6x
observed 32K/128-row gain to avoid unqualified short-context regressions.
Allocated score width is a shape proxy; actual causal lengths and
real-model window coverage can differ. No new GPU read or collective
is added to make the decision. No change is made to the score,
selection, or repair mathematics. Existing explicit modes and
default stock behavior are unchanged.

CPU validation: 6/6 tests passed on PyTorch 2.10.0+cpu, using the
copied source prefix through the new early policy dispatch (not the
complete vLLM runtime); the executed test file blob matches
6571a721a8f3c1a28f91a3931f7863f1f241903c. Scorer, selector, CUDA
capture check and collectives are forbidden mocks in bypass tests.
The GPU benchmark now distinguishes PASS_STOCK_BYPASS from
PASS_STRICT_SET and checks actual dispatch. New GPU test code has
not been run in this session.

```sh
python -m unittest discover -s tests -p test_sm80_prefill_long_policy.py -v
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 8 16 24 32 128 129 --widths 32768 131072 262144 1048576 \
  --shadow --selective --key-reuse --long-context-only
```

Real-model next gate: same known-working image/checkpoint and serving
configuration, with `--graph eager --prefill-shard shadow-rows
--prefill-key-reuse --prefill-long-context-only`. Audit full FP32
score bits and TP replicas, selected sets (including repaired rows),
coverage (PASS versus SKIP_SHAPE_POLICY), and final logits/greedy
tokens/KDA/cache state. First compare stock A/A, then stock/shadow.
Only after correctness passes, run guarded-rows with the same policy
and compare cold-prefill TTFT, prefill throughput, decode speed and
peak memory at matched prompt lengths/output budgets. Shadow timings
are not performance evidence. Also measure actual live-length
distribution and window coverage, including rows outside the
rectangle, before widening the policy or enabling any combination.

### Real-model diagnostic controls and PP planning (2026-12-11)

All new diagnostics default off. Existing candidate score/selection
arithmetic and the conservative paired-prefill shape rectangle are
unchanged. This development does not independently rerun the operator's
A100 result or qualify deployment.

The pinned dense planner defaults to
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512. The score window upper bound
is floor(budget_bytes / (4 * width)). It is 512 rows at width 262144,
256 at 524288, and 128 at 1048576. Actual window shapes depend on
metadata/chunk planning, final chunks and the configured budget.
The current long-context policy excludes rows >128. Measure coverage
before widening the policy; do not infer a 1M TTFT speedup from a
single favorable component shape.

#### Coverage and bounded shadow

In a separate eager C1 TP8 PP3/4 run, add
`--prefill-window-profile shape` to the existing stock or candidate
configuration. This counts observed dense SM80 FP32 pure-prefill
layer-windows, not every model forward or every indexer backend.
Shape mode uses no extra device read; live mode
(`--prefill-window-profile live`) reads the valid-pair count and
synchronizes a scalar. Both are diagnostics, not benchmark modes.
One TP leader per stage emits cumulative JSON histograms every 512
windows and on graceful shutdown. Power-of-two buckets retain exact
observed min/max rows and widths; routes distinguish mode_off,
outer_gate, unsupported_shape, shape_policy, audit_width,
audit_budget, audited, accepted and repaired. Stock observations
are dispatch counts; successful model completion is a separate gate.

A bounded, stock-returning audit example, appended to the known-good
launch configuration (with all other experimental prefill options off):

```sh
--graph eager --prefill-shard shadow-rows --prefill-key-reuse \
--prefill-long-context-only --prefill-audit-scope 4 983040 1048576 \
--prefill-window-profile shape
```

The three scope parameters are LIMIT MIN_WIDTH MAX_WIDTH. Each worker
audits the first LIMIT otherwise eligible windows per layer over its
lifetime, restricted to the inclusive allocated-score-width range.
Start a fresh server for each independent scope. The bounded audit
checks TP decision consensus via a CPU object collective before the
candidate path. Unselected windows return to native stock; a scope
skip is NOT a pass, and no candidate output is published in shadow.
The shape rectangle and all normal eligibility constraints still
apply, so a requested width alone does not guarantee audit coverage.
For earlier contexts repeat with a corresponding width range or use
full shadow on a manageable prompt. Inspect actual PASS records and
all failure logs. Budget exhaustion is not a global model parity
certificate.

Collect logs from all nodes for a single run, then:

```sh
python scripts/sm80_pp_plan.py --windows logs/node*.log --stages 3 \
  --out window_report.json
```

The summary uses only the latest cumulative snapshot for each worker
run, reports missing stage logs, per-stage/layer buckets, candidate
window fraction, allocated-pair fraction and live-pair fraction
(only when complete live counts are available). These are fractions
of the observed dense branch; shadow fraction is audit coverage,
not deployed acceleration. Preserve logs through graceful shutdown
to capture final counts. A crashed server may have incomplete snapshots.
Do not mix restarts in the same report. Keep raw audit logs as well.

After component and real-model parity gates, do unprofiled stock vs
guarded A/B with the same checkpoint/image, context limits, prompts,
prefix-cache settings, graph mode, spec settings, seeds and output
budgets. Compare TTFT, prefill throughput, generation and memory.
Retain original stable settings for the actual baseline.

#### Measured PP layer partition candidate

Use a separate debug run with no shadow, window profiler, Nsight or
experimental PP transport, and enforce eager mode. The target Kimi
93-layer model is identified through its KimiLinearModel and actual
global start/end layer indices. All TP ranks record CUDA-event spans
of each executed local layer; only selected forwards synchronize their
end event. Labels must be unique per independent run and identical
across nodes. Example additions to otherwise matched launch commands:

```sh
# Long-prefill sample near 1M context; fresh run.
--graph eager --pp-layer-profile prefill-1m-a \
--pp-profile-phase prefill --pp-profile-context 983040 1048576 \
--pp-profile-every 1 --pp-profile-limit 8

# Separate decode sample; choose a context range matching the workload.
--graph eager --pp-layer-profile decode-32k-a \
--pp-profile-phase decode --pp-profile-context 32768 65536 \
--pp-profile-every 4 --pp-profile-limit 16
```

Context and phase are scheduling-time C1 metadata, not measured
attention key counts. No prompt text or request IDs are logged. The
profiler records step, stage, TP lane, layer IDs, types and spans.
Specialized decode may bypass ordinary module hooks; such records are
explicitly incomplete and rejected by the offline tool. Layer event
spans are on the observed model stream and only include auxiliary
work when joined by that stream; stage span may include upstream
receive waiting, and excludes subsequent sends/sampling. They are
diagnostic costs, not unprofiled throughput.

```sh
python scripts/sm80_pp_plan.py --stages 3 \
  --scenario prefill-1m-a 1 logs/prefill-node*.log \
  --scenario decode-32k-a 1 logs/decode-node*.log \
  --out pp_candidate.json
```

The parser rejects missing stages/TP lanes, inconsistent scheduler
steps, incomplete layers, duplicate conflicting records and invalid
timings. Each scenario takes the median over matched samples of the
maximum layer time across TP ranks. The DP minimizes the maximum
weighted, normalized sum of contiguous layer costs over all stages
and supplied scenarios. For scenario s, normalization is total
layer_ms / PP size; weight is an operator preference, not a measured
request mix. PP3 and PP4 are supported. The actual existing partition
is the baseline if its stage count matches; override with
`--baseline 31,31,31` only if that is the actual baseline. The result
contains a proposed --pp-layers argument, not an automatically
deployed configuration.

Optional `--forbid-cut N` (repeatable) blocks an internal global layer
boundary, e.g. one disallowed by auxiliary-hidden-state/AttnRes
constraints. These boundaries must be supplied from the actual model
configuration. Optional `--memory memory.json` takes arrays of
nonnegative integer bytes: layer_bytes (93), stage_fixed_bytes (PP),
stage_budget_bytes (PP). They are operator-supplied additive estimates
including required weights, states, KV/cache and fixed memory at the
intended context. An infeasible estimate rejects the plan; a feasible
estimate does not prove peak allocation. Without memory constraints
the result is explicitly not memory-qualified. Stage spans are
reported, not added to layer sums because they can include upstream
waiting and double count compute. The cost model excludes non-layer
embedding, final norm/head/drafter overhead, PP communication,
stage placement effects and nonadditive workspace peaks. A minimax
stage cost mainly targets pipelined throughput; single-request
decode latency can depend on the sum of serial stage costs instead.
Remeasure the full model after repartition and validate exact outputs,
auxiliary-state boundary restrictions, memory/1M startup and latency
before adopting a candidate. No real partition recommendation is
claimed in the absence of measured profiles.

#### CPU validation and remaining gates

Executed 13/13 tests using the actual copied helper modules and planner,
PyTorch 2.10.0+cpu. Verified Git blobs:
- sm80_prefill_telemetry.py c358061c1f43979c5ea118b4bad1765e685f7019
- sm80_pp_layer_profile.py d053d6d2e90f330f9a6eea35f76056488bad7039
- scripts/sm80_pp_plan.py dc870c9d0689ea5fd120ad3c6368ffb94e772470
- tests/test_sm80_profile_plan.py c636c96e22ee0ece95c9a829f8a305093bf5bc38

```sh
PYTHONPATH=overlay python -m unittest discover -s tests \
  -p test_sm80_profile_plan.py -v
```

The tests exercise actual scope decisions, mocked TP consensus,
cumulative snapshots and deduplication, scheduler metadata, actual
PyTorch hooks with mock CUDA events, all-rank profile aggregation,
rejection of incomplete records and exact minimax DP versus exhaustive
enumeration on 60 random constrained problems, plus 93-layer PP3/PP4.
Python compileall on the three copied modules also passed. Full worker
integration, actual GPU event behavior, production log coverage,
partition memory/auxiliary constraints and performance remain untested
here; real-model gate remains PENDING_REAL_MODEL.

### C1 gather workspace capacity and graph memory diagnostics (2026-12-11)

New independent, default-off options:
`--c1-indexer-workspace` and `--memory-report`.
Launcher and startup validation restrict these experiments to SM80 Kimi
K3 93-layer C1 TP8 PP3/4, node-local TP, DP/PCP/DCP=1 and no EP.
The launcher requires text-only, disables startup-plan reuse, and enables
the existing graph-memory estimator for matched fresh profiling.
The new settings are checked across stages/TP lanes.

The pinned `get_max_prefill_buffer_size` originally returns
max_model_len * (576*2//132) * sparse_mla_prefill_workspace_factor.
In the pinned VllmConfig the default factor is 5 through 256K, and 2
above 256K. KimiK3DSAIndexer saves that bound as max_total_seq_len,
which the indexer fake/profile path uses to reserve simultaneous FP8
key and FP32 scale views plus the unchanged radix scratch. Its runtime
path already requests views for the largest actual chunk extent.
The same original capacity helper is used by the indexer metadata builder.

For C1 without context parallelism, a valid prefill has at most one
request and at most max_model_len live key rows. Tightening the helper
to max_model_len therefore leaves request grouping and query subchunk
sizes unchanged: for every valid single-request sequence, its key
extent fits either capacity, and the same dense logits budget governs
the query slice size. The pinned scheduler bounds the sequence by
max_model_len; the runner's prefill CPU upper bounds are exact per
metadata builder comments. Dummy profiling bounds each request by
max_model_len as well. Metadata planning rejects multiple prefills or
an extent outside the new capacity; actual indexer execution rechecks
chunk request count, local extent and PCP/DCP before requesting any
gather views. The cap applies to the initial reservation, not to the
attention/search context. Unexpected metadata fails closed rather
than trying to grow a locked or captured workspace.

At 1,048,576 context, default factor 2 and 128-byte FP8 key plus 4-byte
scale, the logical gather view request falls from 2112 MiB to 132 MiB
per affected GPU/lane (1980 MiB reduction). At 256K default factor 5,
it falls from 1320 MiB to 33 MiB. These are the gather payloads,
excluding alignment and unchanged radix scratch. The actual shared
WorkspaceManager arena is the maximum of overlapping requests, not
their sum; a larger MoE or other workspace can entirely mask this
reduction. Do not multiply by the number of layers or infer a 1980
MiB increase in KV capacity. The option does not touch FP32 logits
budget, owner packets, certificate, stock repair reserve, KDA state,
quantization, K, arithmetic, capture sizes, graph pools, or separate
target/draft workspace lanes. Do not shrink a graph-referenced
allocation after capture. No runtime allocator trimming is added.

Memory reporting logs separate before_profile, after_profile,
before_capture, after_capture and graph_accounting JSON records for
every worker, including shared scratch arena bytes per slot, allocator
allocated/reserved/peak counts, global free memory, graph estimate
and actual capture cost, requested and available KV budgets. The
peak counters have existing vLLM reset scopes; they are snapshots,
not a single global runtime peak. Persistent resources and aliases
are not enumerated. This is diagnostic-only.

Source audit: determine_available_memory sets peak_activation_memory
to transient_peak_headroom + cudagraph_memory_estimate, then subtracts
the estimate once in the initial KV allocation calculation (correct).
The later suggested/cache-plan value adds peak_activation_memory
and actual cuda_graph_memory_bytes, effectively charging estimate
and actual. The diagnostic graph_accounting computes a conservative
alternative using max(estimate,actual) plus the original 150 MiB
margin, and reports the duplicate charge. It does NOT replace the
existing suggestion, allocate more KV, change startup plans, or
reduce the actual graph footprint. Never use it as proof of fit:
graph estimation, actual capture and runtime peaks can differ.
The existing C1 decode launcher already limits request capture sizes
to [1]. Target/draft lane consolidation and graph pool reuse are
intentionally not attempted before actual lifetime evidence.

CPU tests: 12/12 passed on PyTorch 2.10.0+cpu. Tests exercise actual
helper functions, the three pure planner functions extracted from
the indexer source (local copied excerpts, not the entire vLLM
runtime), 600 randomized valid single-request chunk-plan comparisons,
boundary shapes, invalid metadata/config, graph accounting, and
synthetic complete/incomplete per-rank memory reports. Exact executed
helper/test/comparison Git blobs:
- sm80_memory.py df9c18b698b576e720d1450e2352335bbab4a4d5
- tests/test_sm80_memory.py 90ac2f9eaa97aecc0dd528bfefba855498f88b5b
- scripts/sm80_memory_compare.py 9e95b939b9079f395633a6732d1c5f2fe967da3c
- tests/test_sm80_memory_compare.py b239dc5c433456b0cb70c56644d68782863f6a6e

```sh
PYTHONPATH=overlay python -m unittest discover -s tests -p 'test_sm80_memory*.py' -v
```

Real-model qualification: first keep the identical known-working
checkpoint/image, topology, context, batch-token budget, graph mode,
speculation, memory utilization, prefix cache and optimization options
across nodes. Add only `--memory-report` in the baseline and
`--memory-report --c1-indexer-workspace` in the candidate. Use
automatic KV profiling (no manual KV size, no cached plan).
Retain a separate original stable run if it used different profiling
settings. Run both eager and decode graph configurations separately.
Collect all 24 or 32 workers' logs for each single startup:

```sh
python scripts/sm80_memory_compare.py --stages 3 \
  --baseline logs/base-node*.log --candidate logs/tight-node*.log \
  --out memory_comparison.json
```

The tool rejects missing ranks, mixed settings, conflicting duplicate
phase records and workspace lane count changes. It reports per-rank
scratch reduction, available KV budget gain, initial free memory
difference, estimated/actual graph memory and whether capture logs
are complete. The minimum rank budget is a diagnostic, not a token
capacity prediction, because the PP stages have different KV layer
counts/layouts. Same checkpoint/flags, device placement and stable
memory conditions must be confirmed by the operator. A run can have
valid before/after-profile logs and fail later; incomplete capture
logs are explicitly marked and never treated as a deployment pass.

Verify actual 1M startup, resulting context/token capacity, cold
prefill through the full context (leave generation room), repeated
requests and prefix hits, stock A/A and stock/tight exact greedy
tokens/logits/cache states, stable decode graph replay and no locked
workspace growth or OOM. Compare unprofiled TTFT and tok/s as a
separate experiment. Keep the option off on any mismatch, memory
regression or unsupported metadata. GPU runtime integration,
actual memory savings and full-model gates are not yet executed.

### Operator real-model TTFT A/B: paired prefill NOT ADOPTED (2026-12-11)

This supersedes the earlier PENDING_REAL_MODEL *performance* status
for the tested guarded-rows + key-reuse configuration. Operator-reported
results (actual token counts, seconds):

| Requested context parameter | Actual tokens | Stock | Guarded rows + key reuse |
|---:|---:|---:|---:|
| 131072 | 75481 | 14.2 | 69.6 |
| 262144 | 150953 | 35.6 | 106.3 |
| 1700000 | 978841 | 905.0 | 889.7 |

The operator reports successful needle retrieval (7QK-4821) in
all three cases. Needle retrieval is not bitwise score/logit/KDA/cache
state qualification. The component gates remain passed as reported,
but the deployment performance gate is FAIL_REGRESSION / NOT_ADOPTED:
4.90x and 2.99x slower on the two shorter prompts, and a 1.69% TTFT
reduction on the longest prompt with no repeat distribution provided.
Do not infer a statistically significant gain or equivalence from the
single reported long-context comparison. Keep --prefill-shard off
for serving; experimental code remains opt-in for diagnosis.

A separate concluding baseline series of 28.8s (128K), 84.4s (256K),
and 905s (979K) was also reported. The first two numbers differ from
the paired A/B baseline above. Keep those series separate until their
actual token counts, command/config, cache state, repeat/warmup and
timing definitions are established. No raw logs, image/source digest,
or invocation flags were supplied with this report.

Do not attribute the full regression to MoE/KDA dominance or TP
traffic alone. A smaller indexer share limits speedup but cannot
by itself explain a multi-fold slowdown. Source audit identifies
additional hypotheses to test:
- The component benchmark times repeated full indexer paths on a
  fixed synthetic shape, including top-k/certificate/collective/repair;
  not just an isolated scorer. Actual windows can have far more rows,
  varying causal lengths and data-dependent cutoff ties.
- Every guarded-rows window gathers candidates and executes a
  device-to-host .tolist() on rejection flags, introducing a host
  synchronization on the pipeline critical path. Fragmented rejection
  runs can cause full-window repair, with scorer and selector
  recomputation after candidate work is already paid.
- The prefill threshold kernel uses WIDTH as tl.constexpr; the shared
  certificate scan uses WIDTH and TILES as tl.constexpr and its final
  reduction specializes on TILES. Changing widths/tile counts during
  a real prefill can trigger additional compilation/cache misses not
  represented by repeated fixed-shape timing. This is a code-supported
  hypothesis, not a confirmed cause. Measure cold versus warm repeated
  prompts with prefix caching disabled or otherwise controlled and
  record JIT/compile events.
- The optional long-context-only policy only admits width >=262144
  and 16..128 rows. In a valid isolated C1 prefill the metadata width
  is the maximum actual key sequence length, not the requested prompt
  parameter. If that policy was actually enabled and no other flags
  differed, the two shorter reported prompts should take the stock
  scorer. Confirm the exact effective launch config and window
  coverage before attributing those regressions to sharding.
- A prior example audit scope starts at width 983040; an actual
  978841-token prompt does not reach that scope. Use observed actual
  lengths when setting audit bounds; a zero-coverage audit is not PASS.

Next: establish matched stock A/A repeatability and collect window
coverage/rejected/recomputed rows in a separate diagnostic run, plus
bounded Nsight traces of score, selector, certificate, collectives,
D2H synchronization, repair and JIT host stalls. Keep cold/warm JIT
and prefix reuse separate. Do not widen the shape policy, deploy
combined experimental paths or assume an arbitrary TTFT speedup.
Prioritize the isolated C1 workspace memory experiment and measured
PP/layer and prefill bottlenecks. The negative result does not qualify
or invalidate independent paged/streaming/PP experiments.

### Post-regression experiments: dynamic certificate and rank-local pair (2026-12-11)

The reported paired TP8 row-sharding TTFT gate remains
FAIL_REGRESSION / NOT_ADOPTED. None of the changes below reverse that
decision or claim a real-model speedup. All options default off.
Keep the existing stable serving branch and baseline options.

#### Dynamic dense row-shard certificate

New opt-in `--prefill-dynamic-certificate`, only with shadow-rows or
guarded-rows and the dense scorer (no score-block/fused-score). The
prefill-specific threshold, scan and final reduction accept runtime
width and tile count with do_not_specialize, rather than compile-time
WIDTH/TILES. The final reduction still specializes on the next power
of two of ceil(width/4096), at most nine such reduction sizes for
widths through 1,048,576. Other Triton cache-key differences, compiler
behavior, pointer/argument properties and version may still produce
additional variants. This is not a measured compilation count.

The threshold body is unchanged except for the runtime width. The
scan uses the same integer ordering of original FP32 bits, live mask,
NaN and selected-at/above-cutoff counts, with 64-bit row/tile addresses.
The final reduction emits the original strict rejection predicate
directly, avoiding the intermediate eight-column counts and separate
Torch flag expressions. No width rounding or score padding is added.
The existing static certificate and shared decode implementation
remain untouched. Short rows, signed zeros, subnormals, infinities,
NaNs, bad IDs, duplicate IDs, wrong cutoffs and ties keep the same
accept/reject contract. The TP packet, all-gather, host repair decision
and native rank-local repair are unchanged. In particular, do NOT
delete the .tolist() merely to avoid synchronization; the sharded
path needs the rejection flags before it can safely publish results.

New component gate with actual kernels (unexecuted in this session):

```sh
TRITON_CACHE_DIR="$(mktemp -d)" python tests/gpu_sm80_prefill_certificate.py
TRITON_CACHE_DIR="$(mktemp -d)" python tests/gpu_sm80_prefill_certificate.py \
  --step 4096 --max-width 262144 --dynamic-first
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 16 128 256 --widths 32768 262144 524288 1048576 \
  --shadow --selective --key-reuse --dynamic-certificate
```

The certificate test checks static/dynamic flags against explicitly
expected flags at varying widths, including the reported actual
75,481/150,953/978,841 token lengths. It reports first-call and warm
times and sums of first-call latency. Fresh caches and alternating
order help diagnose compilation; first-call differences can include
other initialization costs and are not all attributable to JIT.
The TP8 test preserves the static dense certificate comparison,
stock A/A and strict selected-set gate. Repeat with tied fixtures;
an ambiguous native stock A/A mismatch is not a qualification pass.
Do not assume that a dynamic certificate fixes the reported regression.

#### Nsight critical-path diagnostic

Add `--prefill-regression-trace` to an isolated eager C1 TP8 PP3/4
stock or guarded run using the existing `--nsys-output`,
`--nsys-delay`, and `--nsys-steps` capture mechanism. Do not use
shadow, the window/layer profiler, or paged prefill simultaneously.
The explicit NVTX ranges include SM80_PREFILL/stock_score,
stock_topk, owner_score, owner_topk, certificate_static/dynamic,
candidate_packet, tp_allgather, flag_d2h_and_plan, publish, and repair.
Rank-local pair uses local_pair_score and local_pair_topk.
The annotations themselves do not add device synchronization.
The flag range includes the wait on preceding GPU work, so its host
duration is not exclusively D2H transfer time. Inspect CUDA kernels,
stream dependencies, CPU gaps and collective activity on all ranks;
do not add overlapping CPU/GPU range durations as if independent.

Run matched cold and warm A/A and A/B with identical prompts,
actual token counts, no uncontrolled prefix reuse, graph/spec/image,
batch-token/logits budget and configuration. Keep trace and ordinary
TTFT runs separate. Use a fresh process and controlled Triton cache
for cold comparisons, then repeat prompts with prefix caching off for
warm-kernel measurements. If the short prompts bypass the shape
policy, examine actual dispatch and configuration differences first.
Collect rejected/recomputed rows using the separate window profiler.

#### Rank-local paired scorer: avoid sharding's communication barrier

New independent `--prefill-local-pair {off,shadow,active}`.
Requires prefill-shard off, paged prefill off, C1 TP8 PP3/4 text-only,
node-local TP and no EP/PCP/DCP/static PP. Only pure eager SM80
FP32 prefill windows with one request, E4M3FN 32x128 Q, FP8 K,
FP32 weights/scales, contiguous causal metadata, supported native
Top-2048 backend and output layout are eligible. The conservative
shape policy admits width 262144..1048576, rows 2..12288 and
rows*width < 2**31. Other windows use the original caller path.
This is not a measured crossover; it intentionally avoids shorter
prompts and does not cap the actual search context.

Every TP rank computes ALL its original score rows using the existing
paired scorer (not the sharded scorer) and the exact same native
selector, with the original row geometry and original caller output
buffer. It therefore eliminates the EXTRA TP candidate all-gather,
certificate and host flag/repair decision of row sharding, rather
than accepting uncertified sharded IDs. No new score kernel or
floating-point arithmetic is introduced. The active path trusts the
original metadata/scorer contract, does not audit each window and
is still an unqualified experiment, not a guarded production mode.
Native selector/internal framework synchronization may still exist.

Shadow compares actual paired vs stock live FP32 bits on every
participating rank, independently validates both native selected sets,
and requires strict selected-ID set equality even at a cutoff tie.
It returns the original native stock indices in the caller buffer.
A score/set mismatch raises. Bounded shadow scopes may be used:
unselected windows return to stock and are not audited passes.
Shadow reserves extra full-score/oracle workspace, even with a
bounded scope, so it can reduce available KV capacity. The active
path retains the original score-buffer memory geometry. Shape/live
window statistics now distinguish local_pair:active and
shadow:local_pair_audited, and the offline summary includes the
former in candidate coverage.

Independent component gate:

```sh
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 16 128 256 --widths 32768 262144 524288 1048576 \
  --shadow --selective --key-reuse --local-pair
```

The test does not execute the sharded candidate when --local-pair
is selected. It reports local_pair_ms vs stock_ms and strict set
or stock-bypass gates. Repeat with --ties separately. GPU tests
are implemented but unexecuted here.

Real-model audit, appended to identical known-working launch options:

```sh
--graph eager --prefill-shard off --prefill-local-pair shadow \
--prefill-audit-scope 4 262144 1048576 --prefill-window-profile shape
```

Choose the actual context range using observed widths; do not infer
coverage from the requested context label. Sample multiple ranges
with fresh servers and inspect PASS versus skips. Verify stock A/A,
actual selected sets, logits, greedy tokens, MLA and KDA/cache state;
needle retrieval alone is insufficient. Only after correctness
qualification run unprofiled `--prefill-shard off --prefill-local-pair
active` versus stock. Do not pass --prefill-key-reuse, dynamic certificate
or --prefill-long-context-only in this isolated local-pair mode.
The previous reported 1.5-1.6x scorer-only improvement at 1M is an
operator component observation, not a predicted end-to-end gain.

CPU results: 12/12 tests executed (4 dynamic certificate, 8 local
pair) with NumPy and PyTorch 2.10.0+cpu. The certificate tests execute
AST-extracted actual kernel bodies with a minimal NumPy TL subset and
copied _order/_is_nan functions from the pinned shared certificate.
They compare the static/dynamic threshold bits, every tile's writes,
masked addresses and final flags to an independent oracle. This is
not actual Triton compilation or GPU execution. Local pair tests
execute the actual Python dispatch with mock scorers/selectors,
metadata/TP audit mocks and forbidden active-path audit/D2H calls.
Verified matching local and remote blobs:
- sm80_prefill_shard_kernels.py 647d3ba6d8a6b36c77015e2f9a5475b7dd4d1819
- tests/test_sm80_dynamic_certificate.py d16f6bd72df9df1f4ab73d051b485c8fbfff2589
- sm80_prefill_local_pair.py fbbca158c635e8cdba346c1fecc725ee26df8bd9
- tests/test_sm80_prefill_local_pair.py 0d17cd0c3293864740d96818e83465e7668a49c4

```sh
python -m unittest discover -s tests -p test_sm80_dynamic_certificate.py -v
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_sm80_prefill_local_pair.py -v
```

No full vLLM worker execution, A100 compile, model parity, or new
performance gain was measured in this session. Before further KDA or
Marlin changes, use the existing PP layer profiler and bounded Nsight
traces on STOCK to quantify actual long-prefill KDA, DSA, MoE,
projection, TP and PP costs. Existing KDA preparation/verification and
Marlin/MoE knobs must be benchmarked independently; do not infer that
an alternative experimental MXFP4 backend is faster or mathematically
equivalent. Keep the 31+ tok/s known-good decode path and the real
model performance gate separate.

### KDA prefill metadata and complete Akk store ablations (2026-12-11)

The paired TP8 row-sharding real-model performance decision remains
FAIL_REGRESSION / NOT_ADOPTED. Do not enable it when qualifying these
independent KDA changes. New default-off launcher option:

```sh
--graph eager --kda-prefill-plan metadata
--graph eager --kda-prefill-plan metadata-store
```

Use one mode per run. Both require isolated SM80 Kimi 93-layer C1
node-local TP8 PP3/4 text-only, no EP/PCP/DCP, no experimental
prefill sharding/local pair/paged prefill/static PP, fresh startup
profiling. Startup checks the setting across stages. The new plan is
constructed only for pure prefill with exactly one request, one
positive query extent and no decode/spec-decode tokens, matching
CPU sequence offsets [0,T] and the actual token count. Unsupported
CPU metadata returns the original path. An unexpected device/CPU
offset discrepancy on the candidate plan triggers an asynchronous
device assertion (fatal worker error, NOT a recoverable fallback).
The new optional plan belongs to the current metadata object, not
a process-wide cache; reuse with a different source sequence tensor,
shape/device/dtype or chunk size is rejected. Only the safe-gate
Triton KDA path consumes it, using the same varlen kernels and
chunk size 64. Other backends/unsafe-gate paths retain stock math.
Look for the worker log "SM80 KDA C1 prefill plan dispatched" to
establish that the experiment was actually reached; a startup flag
or this once-only dispatch log is not an exhaustive coverage or
correctness pass.

The pinned prepare_chunk_indices computes GPU chunk counts, uses
.tolist(), builds the indices on CPU and copies them back. It has
an eight-entry tensor-identity cache, so this is not necessarily
a per-layer synchronization. The metadata mode directly constructs
the identical [0,chunk_id] rows from the existing CPU offsets and
int64 [0,ceil(T/64)] chunk offsets (the dtype of the pinned cumsum).
Both use the existing async host-to-device transfer helper.
The original GPU offsets are retained as kernel inputs. An async
device consistency check is added before use. The same index tensor
is passed to the safe-gate intra, gate/cumsum, recomputation,
recurrent-state and output kernels; the explicit offset tensor goes
to the recurrent-state kernel. No recurrent update, gate, normalization,
dot precision, checkpoint, input shape or sequence order is changed.
Actual savings may be small or negative because stock metadata is
cached across layers and the new guard/transfer has a cost.

The metadata-store mode additionally removes the separate zeros
allocation for the inverse Akk buffer. The pinned fused inter/solve
writes ten of sixteen 16x16 blocks of each 64x64 inverse (including
diagonal blocks). The six upper off-diagonal blocks were supplied
by the initial zero fill. The new specialized store writes those six
blocks as +0 with the same live-row masks, after the original ten
stores. The new allocation is empty ONLY in the validated C1
safe-gate BT64/BC16 mode. Every valid row's 64 columns are covered
exactly once, including partial last chunks. The existing dot,
triangular solve, dtypes and lower/diagonal store expressions are
unchanged. The existing autotune key is retained to permit a matched
same-process stock/candidate config; a new process may still select a
different autotune config. Do not claim actual GPU bit parity from
this source-level argument.

For full 64-token chunks, the old logical writes are one full
zero fill plus ten block stores; the new logical writes are sixteen
block stores, saving ten blocks' worth of writes (0.625 times the
Akk payload, or 38.46% of the old logical writes to Akk). Actual
memory traffic, register pressure, allocator effects, kernel time
and TTFT must be measured. This is not a reduction of persistent
FP32 KDA state or of the allocated Akk buffer size.

A100 component qualification (not run here):

```sh
python tests/gpu_sm80_kda_prefill_plan.py --tokens 1 16 63 64 65 129 4096
```

Use actual TP-local head count/dim via --heads/--dim. Test stock
A/A first, compare actual GPU-generated metadata, all Akk bytes
(including upper zero blocks), actual KDA outputs, FP32 final state
and checkpoint state (for T>64), both zero and nonzero initial state.
The benchmark times stock, metadata and metadata-store full calls
with fresh sequence tensor identities, so the component timing
includes cross-forward setup. This does NOT reproduce real-model
amortization across 69 KDA layers. Require exact byte equality,
no new NaNs and actual dispatch. Then compare matched real-model
stock/metadata/metadata-store cold and warm TTFT, tokens/logits,
KDA/cache state, prefix hits and 1M fit; keep the known-good decode
settings and separate graph qualification. Do not deploy based on
component speed alone.

#### Real-model component profiler

Existing PP layer profile now accepts --pp-profile-components, only
for sampled prefill. Use separate stock eager diagnostics, for example:

```sh
--graph eager --prefill-shard off --prefill-local-pair off \
--kda-prefill-plan off --pp-layer-profile stock-prefill-long-a \
--pp-profile-components --pp-profile-phase prefill \
--pp-profile-context 900000 1048576 --pp-profile-limit 8
```

Collect every worker's logs for the same startup/label, then:

```sh
python scripts/sm80_pp_plan.py --stages 3 --components \
  --scenario stock-prefill-long-a 1 logs/node*.log \
  --out pp_component_report.json
```

The hooks measure each layer's inclusive attention and MLP module
spans with CUDA events; KimiK3DeltaAttention, KimiK3DSAAttention,
KimiMoE and KimiMLP are classified separately, with a layer remainder.
Nested DSA indexer timings are included only if an actual module hook
is observed on the same stream. Fused/direct calls or auxiliary-stream
execution can bypass those timings; report missing coverage, not
zero time. The nested indexer is never added to attention twice.
The offline analyzer validates matched all-rank/step/layer profiles and
takes each layer's slowest measured TP lane, using the components of
that SAME lane (not independent per-component maxima). Fractions are
based on the sum of inclusive layer spans over sampled steps, not
end-to-end TTFT or a causal critical-path attribution. Hooks, event
synchronization and stream waits affect diagnostics. Stage/embedding/
sampling/PP costs and overlapped auxiliary work may not be fully
represented. Use bounded Nsight traces to locate individual Marlin
W13/W2/activation/route costs and KDA internal kernels before selecting
another algorithm. No new Marlin arithmetic/backend change was made.

CPU validation executed: 5/5 new metadata/store tests, 3/3 new
component profile tests, 13/13 existing profiling/planner regressions
on PyTorch 2.10.0+cpu. Verified actual copied helper/profiler/planner
and test source blobs:
- sm80_kda_prefill_plan.py 8c0afe60e84ebc5e29518d2a4f6086f8151d0020
- tests/test_sm80_kda_prefill_plan.py 50b8fbbf31710bb56c4988969cf069e707d47f52
- sm80_pp_layer_profile.py ff7e2c8cf3b4fba57ecd2625e21e9cb232843a06
- scripts/sm80_pp_plan.py 28cd418b36c0c2f242f82b5b06e6f438febb0e8e
- tests/test_sm80_component_profile.py 306b79c349a3371f445faf0bead6de6059f29cdb

The KDA CPU test compares 624 integer length/dtype cases to the pinned
formula and executes actual extracted store address/mask expressions
with NumPy to check disjoint complete coverage and the upper-block
zeros. The locally executed store test uses the copied kernel excerpt,
not a Triton kernel or the full upstream overlay. Component tests use
real PyTorch hooks with mocked CUDA events and synthetic all-rank
reports. No A100, actual vLLM worker integration, full Triton
compilation, actual GPU parity, or TTFT gain was verified in this
session. Deployment remains PENDING_REAL_MODEL.
