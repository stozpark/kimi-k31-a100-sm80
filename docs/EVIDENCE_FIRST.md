# Evidence-first campaign reset (2026-12-12)

Status: EVIDENCE_AUDIT_AND_HOST_TOOLING / NO_NEW_GPU_RESULT / NO_DEPLOYMENT.
Reviewed integrated base e23587c4a4ab784435e0f4aa4d656a1b24bd7d7e, stable reference 71e9757
(venv5), exact-context-merge and quality-preserving branch documentation,
component gates, launch policy and pinned benchmark implementation.
This is a prioritization and measurement repair, not an exhaustive
line-by-line CUDA audit or new inference speed claim.

## Non-negotiable objective

C1 target 50 tok/s (minimum 30 tok/s), original Kimi mathematical
operator and precision boundaries, MXFP4 weights, BF16 activation/latent
KV, FP32 KDA state, 1,048,576-token context support on the qualified
four-node configuration. No synthetic acceptance, no approximate
Top-K, no changed precision or sampling rule. Do not replace venv5.

## Actual operator evidence, not a new measurement

| Experiment | Reported result | Decision |
| --- | --- | --- |
| cu130 stock | 9.12/9.13 tok/s at 4K/32K | Historical reference |
| spec4 vector/fused MoE | 12.17 tok/s at 4K | Superseded by Marlin |
| spec4 dual fusion | 12.48 tok/s at 4K | Superseded by Marlin |
| spec4 Marlin-QDQ, venv3 | 33.41/32.86 tok/s | Measured improvement |
| venv5 TP8 PP3 | 34.18/32.70 tok/s | Current short-context reference |
| venv5 TP8 PP4, configured 1M | 31.82/31.43 tok/s, KV pool 2,409,732 tokens | Current capacity reference; not measured 1M-filled decode TPS |
| custom MoE MMA | 3.88 tok/s | Reject |
| static PP graph + fused pack | 33.33/31.24 tok/s; reported KV capacity reduction | Reject tested combination |
| spec7 dual fusion | 8.20 tok/s | Reject tested combination (not all widths on Marlin) |
| TP16 cross-node AR | 14 KiB 93.9 us p50; operator estimates 18-28 ms/step extra in IB fallback | Avoid changing topology without measured net benefit |
| decode row sharding | stock A/A same set, different ordered IDs | Blocked; diagnostic only |
| fused KDA verify | no established gain | Do not promote |
| draft W8A16 | startup failure | Reject tested image/config |

Source: HANDOFF.md, FINAL_TARGET.md, STATIC_PP.md,
TP8_INDEXER_LONG_CONTEXT.md and prior operator reports. The repository
does not contain the raw benchmark/Nsight logs; do not treat old ITL
as measured NCCL or verification-cycle latency. Component proportions
of the CURRENT Marlin-QDQ profile remain unmeasured in available records.

For 34.18 tok/s, 29.26 ms/token must become 20 ms/token: 9.26 ms/token
or 31.64% reduction. For 31.82 tok/s, 31.43 -> 20 ms/token: 11.43 ms/token
or 36.36% reduction. No sum of hypothetical micro-kernel gains can
certify this gap. Convert measured cycle savings to TPOT only with
matched actual emitted/accepted tokens per cycle.

## Highest-evidence remaining optimization

Paired prefill operator-reported TP8 component results (stock ->
guarded rows + key reuse, milliseconds):

| Width | 16 rows | 24 rows | 32 rows | 128 rows |
| --- | --- | --- | --- | --- |
| 32768 | 0.24 -> 0.69 | 0.31 -> 0.67 | 0.38 -> 0.67 | 1.10 -> 0.68 |
| 262144 | 1.41 -> 0.67 | 1.98 -> 0.98 | 2.52 -> 0.97 | 8.39 -> 1.36 |
| 1048576 | 5.55 -> 1.46 | 6.47 -> 1.62 | 8.34 -> 1.56 | 33.26 -> 3.50 |

Single-A100 paired-only scorer was reported PASS_PAIR_ADDRESS_AND_SCORE_BITS
and about 1.5-1.6x at 1M. TP8 strict set component gate was reported
passed, but real-model guard+pair TTFT disproved a deployment gain:

| Actual input tokens | Stock s | Candidate s | Ratio |
| --- | --- | --- | --- |
| 75481 | 14.2 | 69.6 | 4.90 |
| 150953 | 35.6 | 106.3 | 2.99 |
| 978841 | 905.0 | 889.7 | 0.983 |

Keep this combination off. A separate 28.8/84.4/905-second baseline
series is not pooled with these pairs. See the detailed source audit
in TP8_INDEXER_LONG_CONTEXT.md. The existing 262144..1048576 width,
16..128 row long-context-only guard already bypasses shorter shapes;
verify which path actually ran rather than inventing another guard.
If the guard was active, the two short prompts should bypass it.

**First reuse the existing independent rank-local paired scorer**:
it retains all original score rows on each rank and the original
native selector, while avoiding the EXTRA certificate, candidate
all-gather, D2H flag and repair of row sharding. Its component and
real-model speed are not qualified in the new path. Do not widen
the guard or merge another experimental variant. One node is enough
for the first component check, without a checkpoint:

```sh
torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py \
  --rows 16 128 256 --widths 32768 262144 524288 1048576 \
  --shadow --selective --key-reuse --local-pair
python tests/gpu_sm80_prefill_certificate.py \
  --widths 32768 75481 150953 262144 978841 1048576
```

Repeat certificate runs in fresh processes/controlled Triton caches
and alternate order. Cold-versus-warm differences are not automatically
all JIT. If the local pair passes, use the existing bounded shadow audit
and then isolated active A/B, with stock A/A, exact score bits, native
selection, model output and KV/KDA gates. Do not use shadow timings as
serving throughput. Report actual window coverage and actual token counts.
If component results are poor, stop before 32-GPU startup.

## Root cause evidence to collect (not assumed)

Guarded-rows has a source-confirmed device-to-host rejection flag
tolist() after TP all-gather and may recompute a full window when
rejected row runs fragment. Certificate constexpr widths/tile counts
can trigger JIT/cache changes. These are mechanisms, not measured
attribution of the 55.4/70.7-second regressions. Existing NVTX spans
already identify owner_score, owner_topk, certificate, candidate_packet,
tp_allgather, flag_d2h_and_plan, publish, repair and native stock
score/topk. Use bounded trace on the same model and all ranks in
separate eager diagnostic runs; do not add overlapping CPU/GPU
durations or call the host flag wait exclusively D2H transfer time.

First compare matched layer components with the existing
--graph eager --pp-layer-profile LABEL --pp-profile-phase prefill
--pp-profile-components --pp-profile-every 1 --pp-profile-limit N
on both arms (direct launch.py, not a profile wrapper overriding
graph). Same PP partition, exact prompt, cache state and sampled
scheduler windows. Save all TP/PP rank logs with unique labels.

```sh
python scripts/c1_evidence.py prefill \
  --reference stock-eager stock-node*.log \
  --candidate paired-eager paired-node*.log \
  --out reports/prefill-component-delta.json
```

The comparator rejects mismatched sampled windows or layouts and
reuses all-rank/layer validation in sm80_pp_plan.py. It ranks
inclusive KDA/DSA/MoE/remainder deltas across matched windows.
Nested indexer is not added to parent DSA and is compared only with
complete observed coverage. This is not end-to-end TTFT attribution
or a production CUDA graph timing. Follow with separate unprofiled
A/A and A/B. Use the existing --prefill-regression-trace on a
separate Nsight run for fine phase attribution if needed.

## Benchmark correctness repair

The old profile_bench summary recorded requested context as
input_tokens; rank accepted pooled output counts without individual
lengths. Pinned upstream vllm/benchmarks/serve.py saves input_lens,
output_lens, ttfts, latencies and totals, and computes TPOT from
(latency - ttft)/(output_len - 1). Its completions client updates
prompt_len from server usage when present but otherwise can retain
dataset length; the new code explicitly reports that limitation.

New c1_evidence.py validates those detailed results, rejects
individual output length mismatch even when the total is correct,
recomputes p50/p95 TPOT and TTFT, and pairs per-request input/output
length vectors across repeats. Missing raw evidence is not a pass.
For one-token output it reports TTFT only. Existing profile_bench.py
now uses detailed results and saves requested_input_tokens separately,
observed range/vector and scalar input_tokens only when uniform.
Spec counter deltas cover the full benchmark invocation, including
possible untimed probes, not an exact per-request cycle trace.
Length equality is necessary but not sufficient for prompt identity;
use same seeds, prompts, hardware, image, settings and cache.

```sh
python scripts/c1_evidence.py bench --dir reports \
  --reference stock-a --candidate stock-a2 --context 131072 \
  --output 1 --repeats 3 --out reports/stock-aa.json
python scripts/c1_evidence.py bench --dir reports \
  --reference stock-a --candidate paired-b --context 131072 \
  --output 1 --repeats 3 --out reports/prefill-ab.json
```

The context parameter here selects the existing bench.py result
filename (requested length), not verified actual prompt length.
Use fresh labels and matched actual inputs. For output=1 use bench.py
directly with concurrency 1; profile_bench remains decode-only (>=2).
For long runs minimize expensive repeats until a candidate passes
the component gate; the 1M capacity and quality gates are separate.

## Campaign priorities and stopping rules

P0: reproduce venv5 / integrated all-off, collect uninstrumented C1
4K/32K (3/4 node separately), actual acceptance and production graph
trace; fix measured bottlenecks only. The prefill regression diagnosis
and existing rank-local pair component qualification are parallel
high-evidence work, not claims of a decode 50 tok/s gain.

P1: qualify the already implemented independent Marlin/KDA/DSA/AR
candidates on one node against the matched control. Keep only
resource/bitwise and measured-speed winners. The seven recent Marlin
micro-kernel candidates have no device timing; freeze further
similar work until graph/kernel evidence justifies it. No automatic
combined optimization.

P1: preserve the 1M baseline, investigate exact long-context DSA
and KV workspace on measured live shapes. Do not change cutoff ties
or ordered Top-K semantics to force a pass. If needed, diagnose
stock A/A and downstream MLA separately. Existing PP overlap is
large-row eager only, not a proven C1 decode optimization; do not
repeat rejected static PP graph+pack or change PP partition without
matched memory and critical-path evidence.

Deferred: native W13 prototype is still uncompiled and retains
W13 scratch and a counter memset; it is not elimination of W13
materialization. Do not merge until its actual CUDA/bitwise gate
and a trace show a relevant opportunity. Likewise do not expand
AR fusion or change speculation policy without a measured eligible
call site and current-profile evidence.

## Host verification actually executed

7/7 unittest groups passed in local Python, including detailed
trial rejection, one-token TTFT, per-repeat length pairing,
normalized prefill-profile deltas/coverage, and actual
profile_bench.main with mocked server counters/benchmark subprocess
and fixture result JSON. Source blobs match executed files:
- scripts/c1_evidence.py 38b6d65fb4964e4d19ea412f7601f757c48981aa
- tests/test_c1_evidence.py 1d7f2bc07edf55f9d634e07b366c34abd1661b52
- scripts/profile_bench.py 7b69cc9d317c8793047f724964419da09d9101b3
- scripts/c1_metrics.py b0bc6e74f18630494c2f31657eea9e8899fa2f67

Fixture timing numbers are synthetic tests of arithmetic, not fresh
A100 measurements. Full planner/log integration, full host suite,
CUDA compilation and model/real trace runs not executed here. No
A100 or nvcc available, direct Git clone unavailable. No overlay,
kernel, launcher default or stable-branch change in this commit.
