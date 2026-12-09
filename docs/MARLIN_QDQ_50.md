# Marlin-QDQ 50 tok/s campaign (A100 80GB x 24, TP8 PP3, CUDA 13)

## Control and scope

User-measured C1 spec4-marlin-qdq: 33.41 tok/s at 4K and 32.86 at 32K,
median ITL 40.3ms. These are supplied measurements, not results from this
branch. Preserve MXFP4 weights, BF16 activations/latent KV and FP32 KDA state.
Do not replace Marlin GEMMs or lower target precision. Keep the known-good
image and run a same-image spec4-marlin-qdq control first.

The new branch inherits static PP, TP8 AR tuning and other experimental
candidates from optimization/c1-30-sm80. The default named profile is now
spec4-marlin-qdq; all new kernel flags are opt-in.

## New implementations

1. Low-M input QDQ: reuse the existing scale/QDQ kernel with configurable
   (BLOCK_M,BLOCK_K,warps). The 4x512/2-warp default remains available.
   Only eligible contiguous BF16 MXFP4 Marlin inputs with 1..8 rows use
   an explicit configuration. Larger batches retain the original path.
2. Direct E4M3 round/decode: round FP32 significands on the existing E4M3
   lattice, avoiding the intermediate encoded byte/rebias. Same per-32
   scale rule, saturating RNE, BF16 boundary and signed-zero intent.
   This is an algebraic candidate, not certified GPU bitwise parity.
   Independently enable input, epilogue or both.
3. SiTU-QDQ geometry: tune output tile width and warp count, retaining
   W13/W2 Marlin GEMMs, BF16 rounding and all quantization steps.
4. Active-route alignment: TP8 without EP, block size 8, up to 8 tokens
   and 16 routes per token. Sort (expert, original route), scan group
   padding, write routes/expert IDs and padding in one CTA. No additional
   weight copy or expert histogram. Unsupported shapes use stock align.
5. DSpark fused Markov tile: 512/1024/2048/4096, 2048 remains default.
   Cache and sampling use the same tile geometry. This can change inverse
   CDF floating-point reduction order and seeded proposals, so qualify
   distribution/cache/rejection behavior, not just speed. No change to
   target rejection rule or acceptance thresholds.
6. Matched Marlin-QDQ width profiles 1..7 and KDA, greedy control and
   draft FP8 W8A16 candidates. Width support is checkpoint-dependent.
   The previous greedy profile used vector fusion; the new matched
   greedy profile does not.

## Build and tests

Use a fresh upstream checkout, same image ID/digest on each node.

~~~bash
git fetch origin
git switch optimization/marlin-qdq-50-sm80
git pull --ff-only
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-marlin-50
bash scripts/build_sm80.sh ./vllm-marlin-50 kimi-k31-sm80:marlin-50
~~~

Run inside the patched A100 runtime, with the repo mounted:

~~~bash
python scripts/verify_runtime.py --gpu
python tests/gpu_sm80_marlin_qdq.py --quick --out reports/qdq-quick.json
python tests/gpu_sm80_marlin_qdq.py --input-widths 512 1536 2048 \
  --epilogue-widths 256 512 --out reports/qdq-full.json
~~~

Replace example widths with actual local routed latent and padded expert
intermediate widths from your model. The component report contains per-case
bitwise pass/fail and graph timing versus the existing Marlin-QDQ path.
Only select configs that pass every relevant shape and graph replay.
Input aliasing, changed activation values, FP32/BF16 codec edge cases,
route metadata and complete synthetic Marlin output are covered.
A component gain is not an end-to-end gain.

Run inherited PP tests according to STATIC_PP.md before using static
transport. Test the modified fused Markov implementation in the patched
source checkout (with pytest and test dependencies):
~~~bash
python -m pytest tests/v1/spec_decode/test_dspark_fused_markov.py -q
~~~
The source test is the overlaid upstream test (not the repository root
tests directory). Greedy/cache and empirical sampling tests cover every
tile size. Run real workload acceptance/quality checks too.

## Same-image control and candidate flags

All three nodes use the same flags except RANK=0,1,2. Preserve your existing
working context, memory, prefix and batch settings.

~~~bash
python scripts/target_profiles.py --profile spec4-marlin-qdq --seqs 1 -- \
  --layout 3n-tp8-pp3 --rank "$RANK" --head "$HEAD" --iface "$IFACE" \
  --model "$MODEL" --draft "$DRAFT" --text-only \
  --context "$CONTEXT" --mem "$MEM" --batch-tokens "$BATCH_TOKENS" \
  --pp-static off --run
~~~

One-factor changes on that control (all timings unknown):

| Arm | Extra flags or named profile |
|---|---|
| Q1 | --qdq-input-config 1,128,1 |
| Q2 | --qdq-epilogue-config 128,1 |
| Q3 | --qdq-round input |
| Q4 | --qdq-round epilogue |
| R1 | --marlin-route-align |
| P1 | --pp-static direct --pp-static-rows 5 |
| P2 | --pp-static packed --pp-static-rows 5 --pp-fused-pack |
| P3 | --pp-static graph --pp-static-rows 5 --pp-fused-pack |
| P4 | winning P arm + --pp-pack-sampled |
| K1 | profile spec4-marlin-qdq-kda |
| M1 | --markov-block 1024 (also compare 512/4096) |
| H1 | profile spec4-marlin-qdq-w8a16 |
| G0 | profile spec4-marlin-qdq-greedy |
| G1 | G0 + --draft-local-greedy |
| W | profiles spec1/2/3/4/5/6/7-marlin-qdq |

The spec4-marlin-qdq-lowm profile combines example Q1 and Q2; it is not
a measured winner. Use --qdq-round both only after independent round
qualification. The launcher disables startup-plan reuse for new tuning.
For static PP width N, set rows>=N+1. Named profiles append flags last,
so use the corresponding width profile or launch.py directly. To isolate
greedy local communication compare G0 with G1, not probabilistic block
against G1. Head quantization can change draft acceptance; do not deploy
it without validation. Maintain target weights and rejection rules.

Use profile_bench.py and c1_coding_bench.py with unique labels, identical
prompts/seeds, exclusive server and actual acceptance counters. A
50 tok/s target is 20ms/token, not necessarily a 20ms step. At the supplied
33.41 tok/s, a further 1.50x throughput gain is needed (33.2% less TPOT).
Do not infer actual cycle timing or acceptance from median ITL alone.
Test 4K/32K and coding workloads, token agreement at temperature 0,
logits/quality regression, long-context and constrained-decoding paths.
Combine only individually qualified winners.

## Deliberate limits

Native W13 GEMM + SiTU/QDQ epilogue is not implemented here. Gate/up
columns may be owned by distinct CTAs and split-K slices; the final
accumulation, BF16 boundary and 32-channel scale group must be preserved.
Do not simply fuse activation into an arbitrary Marlin write_result.
Likewise a true SM80 IPC all-reduce + attention-residual/RMSNorm fusion
needs a model-specific dependency analysis and distributed CUDA parity;
Blackwell-only GEMM-AR is not an Ampere implementation. Existing TP8
AR configuration is inherited; this branch does not introduce a new
collective algorithm. These two projects remain open pending traces
and physical GPU testing.

## Verified in the authoring environment

CPU algebra/index tests (3 tests) passed for all 65536 BF16 input bits,
50000 random FP32 bit patterns plus rounding boundaries, and route
padding/indexing for 1..128 routes. The committed CPU test blob matches
the locally executed file. They do not run Triton or CUDA. Full host
suite, CUDA build, GPU bitwise/graph/parity tests and 24-GPU speed/quality
measurements have not been run by the author. GitHub clone is unavailable
in the local authoring environment (DNS); connector source/manifest checks
are not a substitute for execution.
