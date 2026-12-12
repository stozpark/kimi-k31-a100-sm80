# SM80 Marlin slice-local routed A address reuse

Status: SOURCE_IMPLEMENTED / CPU_ADDRESS_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.
Base be57f4af0715c8401c606b1d2c939f434eb6a4fa.

## Target and invariant

Stock fetch_to_shared computes the routed A row from the shared
metadata and multiplies it by a_gl_stride for each fetched K tile.
The route metadata is invariant throughout a live slice; init_slice
publishes the next route and start_pipes is called again for every
active slice. The three stock M8 BF16/MXFP4 E8M0 geometries all have
threads/a_gl_rd_delta_o >=8. Iteration 0 is the only potentially
valid A write; any later iteration has row>=8, stock sorted_row=0,
and a false predicate. Cache the first row's signed int64 base at
start_pipes; for later iterations use zero exactly as stock does.
Replace the runtime stride quotient with the identical compile-time
threads/a_gl_rd_delta_o in this specialization only. Keep every
cp.async call, predicate, shared destination, pipeline stage,
commit/wait/barrier, B/scales address, MMA and Split-K operation.
No load is deleted from the A/B global traffic and no arithmetic
on model values changes.

For L active K tiles in a slice, source-level shared row lookup
and row-stride multiplication occur once instead of L times for
threads that map to a row <8. The modeled repeated lookup/multiply
count drops by (L-1)/L (0% for L=1, 75% for L=4, 93.75% for L=16).
This is not an instruction count or speed estimate: nvcc may already
hoist operations, and a longer live range may raise register pressure.
The existing strict resource gate rejects additional register/local/
shared usage or reduced occupancy. Do not weaken it to force selection.

## Implementation and verification

Independent --marlin-a-row-base; three extra M8 MoE specializations.
Same stock selector, geometry, grid and Split-K; dense Marlin generator
output unchanged by design. No combined instantiation. Existing
require mode rejects any fallback. The prior template is reconstructed
byte-for-byte by removing the new constexpr parameter, static guard,
cached register, candidate branch and start_pipes refresh.

Actual local Python unittest execution: 2/2 groups passed; 257
pipeline lengths, 1,620 modeled active slices, 1,760,256 comparisons
of exact addresses/predicates, including partial slices, metadata
changes, M8 padding and synthetic signed-64-bit row offsets.
Test blob c83a6337914a6a03ea1b6e27992a4005043b20b3. This executes
a model of the formulas, not the compiled CUDA kernel. Actual source-matched
generator regression suite: 3/3 unittest groups passed, including
7,168 modeled metadata cases, 1,512 modeled DP/Split-K schedules,
12 independent extra instantiations (three per candidate), identical
stock selectors and unchanged dense output. Local files matched
committed blobs af23f8e8b71770dcb7d29a351f39bab316756a13 (generator)
and 857ce9acb6df7d8ef33532d5656d8bce0bc104db (test).
Full launcher tests are not yet executed. No direct
clone (DNS failure), CUDA compiler or GPU/model access. Do not infer
actual latency, resource usage or official-runtime parity.

After fresh build and all-off qualification against unchanged venv5:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_marlin_meta_warp.py --candidate a-row-base \
  --shapes 128x128 256x128 512x256 1536x256 7168x512 --rows 1 5 8
```
Substitute the actual local W13/W2 dimensions and expert count.
Check W13, SiTU-QDQ, W2 and MoE output bits, locks, graph replay,
compute-sanitizer, compiled SASS and register/occupancy gate. Compare
paired real-model TTFT, TPOT, accepted tokens and 1M memory capacity.
Match startup-plan and graph-memory estimation settings in the stock
ablation; also qualify against unchanged venv5. No deployment without
quality/capacity parity and demonstrated net speed benefit.

## KDA V-tile follow-up

The prior V-tile helper and host test were transferred verbatim from
the committed source and their Git blob hashes verified:
b7b0bab0fa9e408d0c23c25cb6b3ce74a14d22b5 (helper) and
d2169fa79d732aa0c94a8ea12fdae9d72bc909c6 (test).
Actual local unittest run passed both groups (108 dispatch and
1,176 symbolic ownership/write-order cases). This is not a CUDA
recurrence or launcher test.
