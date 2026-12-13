# Integrated exact SM80 — handoff (2026-12-11)

Status: SOURCE_INTEGRATED / GPU_UNQUALIFIED / NOT_DEPLOYED.

Parents: Prefill `c902dcab777a932481a6c070405a22ca5c680d0d`; Decode `ccb7ef209aa250f2e053c46439d418290e427f9c`; common ancestor `298041308bf16ae67e35059fadca4ac1136c24ba`.
Stable operator reference: `optimization/marlin-qdq-50-sm80` / `71e9757`, venv5; preserve the actual working image and launch command. Last operator-tested context candidate `bcc2c1a`; 122 later Prefill commits are not covered by that test. No merge to main or change to either original branch.

All 25 nonoverlapping Decode files are imported by original Git blob SHA.
Only launch.py and overlay/manifest.json overlap; merge retains every
Prefill launcher line and all Decode additions. Manifest uses the same
pinned upstream and merges independent path entries. Default profile
is unchanged. Integrated policy blocks mixed unqualified Decode/Prefill
experiments; all four new Decode controls default off. Added host tests
compare command/env to the two source references, but these are not
GPU performance tests.

Operator-reported evidence: 3-node spec4-marlin-qdq 34.18/32.70 tok/s
(4K/32K), 4-node TP8 PP4 31.82/31.43, 1M capacity success with
2,409,732 KV tokens; 32K TTFT 5.440s. These are supplied measurements,
not independently rerun. MoE MMA 3.88 tok/s, static PP graph+fused pack
33.33/31.24 (KV 244K->215K), spec7 dual fusion 8.20, draft W8A16 startup
failure, decode row-shard stock A/A ordering failure, prefill guarded rows
+ key reuse TTFT 14.2->69.6 / 35.6->106.3 / 905->889.7 s: do not deploy
these configurations. Fused KDA verify showed no established gain.

Next: use a new build/environment, run host tests; qualify all-off integrated
against actual unchanged venv5 on the same nodes/checkpoint/flags. Require
matched greedy output, logprobs, KDA state, cache, acceptance, memory fit,
warm/cold TTFT and TPOT, p50/p95 with repeated paired runs. No numerical
precision/rejection changes and no performance regression. Only then
qualify one candidate at a time. Never replace venv5 based on source merge,
component tests, or a single benchmark. See docs/INTEGRATED_EXACT.md.

No actual A100 access or direct clone in authoring environment; GitHub
object/diff checks are not CUDA compilation or host test execution.

## Marlin diagnostic development

Base `47829ae`; added default-off eager Marlin NVTX tracing for six actual
stages, plus launch isolation and host tests. Source check: removing all
six wrappers and one import reproduces the prior Marlin source byte for
byte. No operands, dtype, rounding or kernels changed. The Python scope
wrappers have small host overhead even when off; no speed equivalence
claim. No direct clone (GitHub DNS fails in authoring container). CPU
suite/GPU execution pending; see docs/MARLIN_COMPONENT_TRACE.md.
Next: qualify all-off vs venv5, then collect the diagnostic traces and
select W13/W2 kernel work using measured bottlenecks. Existing 1M and
Decode opt-ins remain unqualified. BF16 cache precision difference is
accepted, but do not change model equations or introduce approximation.

CPU evidence (this development session): 164/164 source-matched policy and
NVTX scope contract cases passed in local Python using mock NVTX. Exact
Git blobs: trace helper d10915b9097bda117f4c303cf205efa634ee3dd0;
launcher policy 99dc7a12f154075e3591c7928dd8cafa6c146f86. The sweep
checked accepted/rejected settings, TP/PP guards, disabled-policy
noninterference, exception-safe balanced scopes and env flag reset.
This was a standalone test of those two exact blobs, not execution of
full launch.py or GPU NVTX, full host suite, CUDA build or inference.

## Marlin kernel development: warp route metadata

Base `32578579204f6b11c3a37b05e6bc998d8dc1c396`. Rejected same-block metadata reuse after an actual
CPU schedule test failed its positive-reuse assertion: 1,512 modeled
shapes, 944,802 metadata updates, zero repeated adjacent block visits.
Replaced with separate SM80 M8 warp metadata preparation: exact IDs,
BF16 router conversion, ballot/popcount, valid count in unused shared
prefix padding. Preserve async drain, two CTA barriers instead of three,
original GEMM arithmetic/grid/Split-K/FP32 reduction. No speed claim.
Default-off `--marlin-meta-warp`; actual stock selector determines geometry,
resource/occupancy gate before candidate dispatch, strict GPU require mode.
Three extra MoE specializations; dense generator/stock selector unchanged.

Local execution: 3/3 new CPU tests PASS (7,168 metadata cases, 1,512
schedule cases, actual generator). Executed files matched Git blob SHAs
36ea4936e3b254c4d107599bf5c5d0e115c94403 (test) and
ae8357551f8d5be8be2b376c04df884b78d1ea9c (generator). Direct git remote
access failed DNS; files transferred from connector output and hash checked.
Template restoration check passed. Full host suite, GPU compilation,
bitwise intermediate GPU gate and real inference performance pending.
See docs/MARLIN_META_WARP.md. Next: test integrated all-off vs venv5,
then candidate resource/bitwise gate and real-model A/B; do not relax
resource checks or activate other experiments to manufacture gain.

## Marlin expanded scale reuse candidate

Base `5d2f6c0`. Three independent M8 BF16/MXFP4 specializations
expand each shared E8M0 group once instead of twice in the consumed
subtile pair; use the original helper and copy all expanded bits to the
odd buffer before lookahead overwrites the even buffer. No change to
MMA, multiplication, reduction, global weight reads or tile selection.
Default-off `--marlin-scale-reuse`, isolated from `--marlin-meta-warp`.
Host JS dataflow model 1320/1320 cases passed; 25200 subtile
comparisons. Added Python tests and GPU require-mode gate; neither
executed here. CUDA compilation and device equivalence/performance
pending. No speed claim. See docs/MARLIN_SCALE_REUSE.md.

## Marlin tail register-load candidate

Base `38dd3a1`. Isolated `--marlin-tail-load` removes only final
unused buffer-0 lookahead per M8 K-slice; no global fetch, async
synchronization, MMA, scale arithmetic or Split-K change. Existing
B packing address and bank-layout model found no reason to swizzle.
Local Python host test (blob 9bfb35922651dcd537b0fe9bcf96d5677d09546b):
3/3 groups passed (1,285 liveness, 720 partition, 189 layout cases).
Actual CUDA build/device qualification pending. Short-K W2-like
shapes show larger modeled opportunity than long-K W13-like shapes.
Pinned upstream E8M0 extreme-value conversion caveat recorded;
native runtime/checkpoint parity is not established. See
`docs/MARLIN_TAIL_LOAD.md`.

## Direct E4M3FN codec audit

Existing direct BF16 decode already fused into MQA, no duplicate
optimization. Paged direct-mode SM80/E4M3FN guard tightened, arithmetic
and all-off unchanged. Executed scalar AST CPU test: 254 finite codes
exact, two NaN constructions checked, all 256 E8M0 scale codes modeled.
2/2 unittest groups passed (test blob d02e3377d8c2103d9c888062ae6ff84009beb147).
E8M0 code zero handling is existing intentional behavior, not changed.
Added strict GPU direct-codec + prefill/paged score and replay test;
CUDA and actual model unqualified. See docs/MQA_DIRECT_CODEC_AUDIT.md.

## Compact dynamic prefill certificate

Base `6118535`. Default-off `--prefill-compact-certificate`,
independent of the dynamic reference. Reuse exact threshold.
Eliminate the second selected-score gather by the validated
cardinality/minimum invariant. Fuse ge/NaN count into one signed
statistic per tile, with int64 final sum and proven bounds.
Skip scan of bad and fully selected rows. Three launches remain.
CPU extracted-body test 3/3 groups (3060 rows, including 1M;
original dynamic and oracle match), exact new test blob
cb463b2b452b95cc1f24d48576ccfd0ccb449ed7 and kernel snippet
c8e50270427a62fc3e39d732b2240f291c4f4738.
GPU, full launcher suite and real-model parity/speed pending;
no fix for existing stock A/A ordering or known TTFT regression.
See docs/PREFILL_COMPACT_CERTIFICATE.md.

## Stock recurrent KDA FP32 state cache hints

Base `42f1651`. Stock recurrence already keeps FP32 state resident
in registers. Do not remove speculative slot writes: accepted
prefix is unknown during verification. Independent default-off
`--kda-stock-state-cache stream-store|stream-rw` targets stock
recurrent kernel (NOT two-stage fused verify). Only cache modifiers
change; full original kernel restored byte-for-byte after removing
two constexpr args and modifiers; packed decode unchanged. CPU
policy 3/3 tests passed (25 eligible and 18 ineligible shapes,
mode/fallback checks). Helper blob fb2da0c738910327ff0eab2dd0b1780166f9a983,
test blob 3429ddc4ac95c811c6adba57d4356012e944dbe8. Full integration,
Triton/CUDA, graph replay, and real model measurements pending.
See docs/KDA_STOCK_STATE_CACHE.md. No state slot, precision or
arithmetic change, no logical state traffic reduction claimed.


## Stock recurrent KDA V-tile candidate

Base `f3af2f5d`. Stock BV4 C1 schedule was tuned on GB300.
Independent default-off `--kda-stock-vtile 8|16` partitions the
same FP32 V rows into fewer CTAs, reducing repeated per-CTA
Q/K/gate work without editing the Triton recurrence body. Keep
one warp, four stages, every state slot and stock cache modifiers.
Screen to BV4 shapes and >=96 CTAs; no claim of occupancy or speed.
CPU 2/2 test groups passed (108 dispatch and 1,176 symbolic
ownership/write-order cases); exact helper/test blobs recorded in
`docs/KDA_STOCK_VTILE.md`. Full launcher tests, CUDA compilation,
resource/bitwise gate, model and speed qualification pending.
Run the existing KDA component harness with `--experiment vtile`,
not the two-stage verify candidate. No promotion or deployment.


## Marlin routed A row base candidate

Base `be57f4a`. Default-off `--marlin-a-row-base` hoists only
slice-invariant shared route lookup and signed int64 row-stride
product in the three M8 BF16/MXFP4 geometries. Every active slice
refreshes after metadata publication. Preserve even masked A
addresses and all cp.async, synchronization, B/scales, MMA and
Split-K operations. Same stock geometry/resource gate, independent
require-mode W13/W2 tests. Template restoration passed. Actual
local CPU model 2/2 unittest groups passed: 257 pipeline lengths,
1,620 slices, 1,760,256 address/predicate checks. Test blob
c83a6337914a6a03ea1b6e27992a4005043b20b3. Re-executed prior exact
KDA V-tile helper/test (both SHA-matched), 2/2 passed. Actual source-matched generator suite 3/3 passed, including
12 extra instantiations and unchanged stock selectors/dense output.
Full launcher, CUDA, resource/bitwise and real-model speed gates pending.
See docs/MARLIN_A_ROW_BASE.md. No performance claim or deployment.


## SM80 direct FP4 BF16 codec

Base `ee5ab93`. Default-off `--marlin-fp4-codec` uses
integer byte permutes to reproduce stock E2M1 dequant(false)
BF16 lane bits, eliminating only its exponent-bias multiplications.
Keep separate grouped scale multiply, MMA, FP32 state/accumulation
and all reduction/pipeline synchronization. Source reconstruction
passed. Actual C++ host model 2/2 tests passed: 165,536 packed words,
1,324,288 BF16 values and 512 symbolic pipeline lengths. Header/test
Git blobs match executed files, recorded in docs/MARLIN_FP4_CODEC.md.
Do not remove CTA barriers or tail drain based on the queue model.
Actual source-matched generator regression 3/3 passed, including 15
extra instantiations and unchanged dense/stock selector outputs.
Added standalone actual stock SM80 codec bitwise probe and W13/W2
require-mode regression path; CUDA and full integration tests pending. Existing strict resource gate and stable serving version
unchanged. No speed or native runtime equivalence claim.


## Marlin register-local Split-K and router epilogue

Base `8f4ceef`. Added independent default-off `--marlin-direct-reduce`
and `--marlin-router-reg`. First bypasses thread-private sh_red
round trip in non-first FP32 global reduction; same C_tmp indices,
add order and lock protocol. Second applies identical __hmul2 to the
post-transpose packed BF16 int4 in registers, without scratch
writeback/reload. No early router multiplication, no reduction,
precision, shared transpose or synchronization change. Same stock
geometry/resource gate; no combined candidate. Template reconstruction
passed. Actual host tests 3/3: 100,001 FP32 fragments, 655,360 BF16
packed cases, scratch producer/consumer ownership and forced Split-K
geometry. Source-matched generator 3/3: 21 total extra instantiations
(six new), unchanged dense/selector output. SHA-matched evidence in
docs/MARLIN_REGISTER_TRANSFERS.md. Added real-op forced Split-K
component gate (explicit geometry, 8/16 participants) and W13/W2
bitwise/replay integration. CUDA, full launcher and model tests
pending. Source-level shared bytes may already be optimized by nvcc;
no throughput claim or deployment.


## Evidence-first reset

Base `e23587c`. Re-audited operator evidence and existing branches.
Marlin-QDQ remains the only measured major decode gain; freeze additional
unprofiled micro-kernel variants, do not revive failed MMA/static PP
graph+pack/spec7 dual fusion. Paired scorer's reported 1.5-1.6x 1M
component gain and guarded-rows real TTFT regression justify qualifying
the already implemented rank-local pair first, not another sharding
variant. No raw current-profile Nsight attribution available.
New c1_evidence.py compares detailed C1 per-request observed lengths,
TTFT/TPOT and exact matched prefill schedule component deltas. Repaired
profile_bench summary (requested vs observed token counts, reject pooled
output false passes). 7/7 source-matched CPU unittest groups passed,
including mocked benchmark execution. Actual full planner, GPU, runtime
and performance unqualified. See docs/EVIDENCE_FIRST.md for the measured
ledger, prioritization, commands and stopping rules. No serving runtime
or stable version modified.


## Prefill evidence follow-up: budget-shaped windows and C1 metadata

Base `f092432`. Modeled the pinned dense single-request chunk
planner with 512 MiB logits budget, 4096 scheduled tokens, no prefix
or compression. At 978841 actual tokens, cap=137 rows, 29 full
windows and one 20-row final chunk; old optional 16..128-row
long-only policy covers only 1.0094% of modeled live pairs vs
93.0497% for existing local pair (NOT observed coverage/speed).
No guard widening. Verify exact original flags and actual window
logs. Refined the already existing rank-local pair using an explicit
ordinary single-request unsharded metadata proof (ks==0); reuse
ks/ke in same native per-row Top-K and avoid redundant relative-end
and zeros_like operations. Shadow validates proof and retains stock
reference; nonzero-start/unsupported/all-off paths remain.
Fair TP8 harness output buffers/ends, explicit --zero-start, plus
one-arm cold/first vs warm growth diagnostic on real budget-shaped
windows. 17/17 CPU test groups executed with matching blobs; new
growth script syntax-compiled only. No CUDA/model measurement or
speed claim. See docs/PREFILL_WINDOW_EVIDENCE.md.


## Production decode graph evidence

Base `79a2d8c`. New read-only offline `scripts/decode_trace.py`
and single-request `scripts/capture_decode.py` for the known-working
graph control. Use actual token IDs, bounded profiler API, verified
server usage, per-node SQLite, explicit local windows and complete
TP8 lane coverage. Distinguish summed kernel duration, per-category
union, exclusive time, overlap and no captured activity. Reject
mixed/missing CPU iteration markers; never align independent node
clocks or treat enqueue ranges as device completion. Kernel names
are hints only. Real graph trace and actual attribution still
missing. Host 8/8 synthetic SQLite/mock HTTP groups executed, blobs
match. See docs/DECODE_TRACE_CAMPAIGN.md. No new kernel or
stable-serving changes. Preserve evidence-first freeze.


## PP transport evidence isolation

Base `820a49a`. Source audit of pinned stock PP metadata, P2P,
TP reconstruction and persistent graph-input copy. Old timing
confounded static transport and packed sampled broadcast, omitted
stock persistent copy and draft broadcast, waited metadata in timed
loop. Repaired tests/gpu_sm80_static_pp.py timing schema v2 with
four arms, paired max-rank wall times, balanced order, explicit
model-schema input, per-edge logical wire accounting and untimed
input/broadcast checks. Added scripts/pp_topology_probe.py for
separate local TP8 AR/AG and concurrent eight-lane adjacent-edge
PP ping-pong; not wire-only or model critical-path timing.
Source-matched CPU contracts 4/4 passed, 1152 wire cases.
Raw probe syntax/help checked only; distributed GPU harness not
run. No new inference path or measured speed. See
docs/PP_TRANSPORT_EVIDENCE.md. Existing rejected static graph+pack
remains rejected, venv5 and launcher/overlays unchanged.
