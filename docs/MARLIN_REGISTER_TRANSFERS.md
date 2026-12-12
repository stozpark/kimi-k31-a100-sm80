# SM80 Marlin register-local reduction and router epilogue

Status: SOURCE_IMPLEMENTED / HOST_CPP_AND_LAYOUT_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.
Base 8f4ceef11d54b1c8eda50abb00c5458b0cad3847.

## Independent candidates

1. --marlin-direct-reduce: in global_reduce_fp32's non-first Split-K
   participant, each active thread loads its own int4 from the original
   C_tmp address. Instead of writing and rereading sh_red[threadIdx.x],
   bitcast the four original words and perform the same ordered FP32
   additions to the same accumulator elements. The stock even-fragment
   selection, active thread set, first/last conditions, C_tmp stores,
   lock acquire/release, CTA barriers, grid and Split-K partition are
   unchanged. No reduction reassociation.
2. --marlin-router-reg: after stock write_result's BF16 conversion and
   shared-memory transpose/barrier, load the consumer's int4 once,
   unpack the same four BF16x2 pairs, apply the same __hmul2 with the
   original duplicated BF16 router score, and write the result directly.
   Preserve all row predicates, output addresses and loop increments.
   The stock atomic path remains in source; the candidate is only
   dispatched with use_atomic_add=false, and bypass is only used when
   mul_topk_weights is true. Do not move multiplication before BF16
   conversion or the shared transpose. No fusion with SiTU, QDQ or
   quantization-scale math.

Both candidates are independent mode specializations for the same
three M8 BF16/MXFP4 E8M0 geometries. The original selector chooses
geometry/grid before the existing strict resource/occupancy gate.
Default-off, no combined instantiation; require mode rejects fallback.
Template restoration after removing the new parameter, include,
static guard and branches reproduces the preceding source byte for byte.
Dense output and stock selector are unchanged by the generator test.

## Source-level opportunity, not a speed claim

Stock M8 global_reduce_fp32 visits k=0,2,4,6. Removing an int4
shared write and read for each gives 128 logical scratch bytes per
active thread on a non-first split: 8 KiB for a 128-column tile or
4 KiB for a 64-column tile. No global bytes or floating-point additions
are removed. Slices with only one CTA do not use this path.

Router-reg removes the post-multiply int4 scratch write and reread,
32 logical bytes per valid int4 output (8 BF16 elements), or up to
4 KiB/2 KiB for full M8 N128/N64 tiles. The shared transpose and its
synchronization remain. Real padding reduces the opportunity.
These are source counts, not measured transactions; nvcc may already
eliminate some round trips, and packing/unpacking may increase
instructions or registers. Inspect SASS, not just the source.
The resource gate must not be relaxed to force selection.

## Executed host tests

Actually compiled the committed helper with C++17 and a CPU model
of CUDA BF16 intrinsics; 3/3 unittest groups passed:
- 100,001 FP32 fragment cases (random finite input bits and signed-zero
  edge case), comparing the four additions against a scratch copy.
- 655,360 packed BF16 cases, each with eight values (all 65,536 bit
  encodings at each of ten modeled router scores), comparing the
  packed output against the same modeled stock BF16 multiply.
- All three M8 geometries, 27 valid-row cases: distinct read ownership,
  exact producer coverage, no dependence on prior reduction scratch.
  Also 12 explicit grid/tile combinations for the forced Split-K gate.
Header and final test blobs match the executed files:
4f7ee861b594afe81ee2efedbbd4862bd1de7421 and
b8556aecf0e81594aab62202ad12c5f72b3af4cf.

Executed the source-matched generator regression suite: 3/3 passed
(7,168 modeled metadata cases, 1,512 modeled schedule cases, 21
extra MoE instantiations total, six new; stock selectors and dense
output identical). Local generator/test blobs:
8a2bc8fa5ed8d54e10214c56f5e94532eeb7795e and
76379d890e82df3054becdafd4ff8a45a53a2347.

The BF16 test uses an emulated intrinsic shared by both arms, not
device arithmetic. These tests do not execute CUDA, the complete
kernel, memory ordering, the full launcher or inference.

## Device qualification (not executed in authoring environment)

First build a fresh isolated image and qualify integrated all-off
against unchanged venv5. Then test one candidate at a time:

```sh
python scripts/host_check.py --torch-contracts
for mode in direct-reduce router-reg; do
  python tests/gpu_sm80_marlin_register_transfers.py --candidate "$mode"
  python tests/gpu_sm80_marlin_meta_warp.py --candidate "$mode" \
    --shapes 512x256 1536x256 7168x512 --rows 1 5 8
done
```

The new forced Split-K test calls the real registered routed Marlin
op with explicit (thread_k,thread_n), blocks_per_sm=1 and one M8
route block. K=1024, N=256, grid>=32 implies no DP tiles and
one K tile per CTA stripe; each output column tile has 8 or 16
participants. Thus the non-first global reduction executes.
It tests all three geometries, valid rows 1/5/8, router off/on,
changing expert/input/weight data, signed-zero/unit/random scores,
eager and graph replay and lock reset. The additional W13/W2 gate
checks actual routed MoE intermediates on representative shapes.
Neither test has been compiled or run on GPU here. Replace
example shapes with actual checkpoint dimensions as needed.

Before promotion, require actual CUDA compilation, bitwise component
parity, compute-sanitizer, SASS and resource results, then paired
4K/32K/1M real-model inference performance, acceptance, quality,
TTFT/TPOT and memory capacity. Match startup-plan and graph-memory
profiling in the stock ablation. No speed or official-runtime
equivalence claim and no deployment. Direct clone was unavailable
in the authoring environment; only host tests listed above were run.
