# Exact TP8 DSA decode workload partition (experimental)

Base: `71e97577c2d822fe0a1f2a3aede91a4b8ac03f73`. No GPU compilation,
component parity, or model speed/quality result is claimed.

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

Use the projected **24 x (stock_us - candidate_us)** critical-path cycle
savings as a proxy, not a measured full-model speedup. For a 1M baseline
of 20.7 tok/s and 1.35 emitted tokens/cycle, a 28 tok/s target requires
about 17 ms cycle savings (~708 us per DSA layer). For short contexts,
do not accept a material regression. If the component cannot reach a
worthwhile saving, skip the 32-GPU A/B.

## Target launch (only after gates)

Use existing target_profiles.py, model/draft paths, head, rank, interface,
and all existing serving/security flags. Add:

```bash
--profile spec4-marlin-qdq --layout 4n-tp8-pp4 \
  --pp-layers 24,23,23,23 --pp-static off --seqs 1 --text-only \
  --context 1048576 --mem 0.97 --batch-tokens 4096 --tp-indexer-shard rows
```

Rollback: remove the new flag (or set `--tp-indexer-shard off`).
No stable branch or default numerical path has been changed.
