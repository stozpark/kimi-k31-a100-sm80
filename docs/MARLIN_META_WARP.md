# SM80 Marlin warp route metadata preparation

Status: IMPLEMENTED / HOST_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.

## Rejected initial idea
Reusing metadata on consecutive visits to the same route block had no
opportunity in the tested schedule. The first CPU test deliberately
required positive reuse, failed, and was used to reject that design.
For 1,512 M8 schedule configurations (parallel blocks 1..128 sampled,
K tiles 2..64, N tiles 1..48, grid 108/216/324/432), the model counted
944,802 valid metadata updates and zero adjacent same-block visits.
This is not a device trace and is limited to the tested grid/shape family.
The failed candidate is not included in the published implementation.

## Replacement: first-warp metadata
Stock read_moe_block_data copies IDs to shared memory, counts valid IDs,
derives row IDs and stores optional BF16x2 router weights. Its count
lives at sh_new and therefore needs a post-read barrier before scratch
reuse. The candidate loads eight exact route IDs into registers, retains
async commit/wait and a prior-consumer CTA barrier, and uses first-warp
ballot/popcount. It writes identical sorted/derived IDs and router
weight conversion. The count is stored in the existing 128-byte metadata
prefix at bytes [96,100), disjoint from ID arrays [0,64), weight pairs
[64,96) and GEMM scratch [128,...). It retains the publication barrier.
The next metadata update's first barrier protects prior consumers.
Three CTA barriers become two per metadata preparation, not per whole
GEMM. No extra global buffer, kernel launch, tile/grid change or
cross-request reuse. No measured device latency improvement claimed.

The stock template defaults warp_route_meta=false. The original selector
and geometry are used first. Three separately generated SM80 M8
BF16/MXFP4 E8M0 kernels can replace only the selected kernel pointer.
No MMA, FP32 accumulation, quantization, route selection, lock order or
output cast change. Dense generator output is unchanged. Runtime
eligibility is limited to SM80, group size 32, M8, BF16, no bias/ZP/atomic
add, FP32 reduction and 1..8 rows with top_k=16 or <=128 expanded rows
with top_k=1. Compare compiled registers, local/shared bytes and active
CTA occupancy; reject resource increases or insufficient residency.
The candidate might not pass that gate. Off uses the stock specialization,
but adds a host getenv check; recompilation may also affect stock.
Physical all-off A/B against venv5 remains mandatory.

## Evidence and qualification
Executed the exact generator and CPU contract source locally:
generator blob ae8357551f8d5be8be2b376c04df884b78d1ea9c;
test blob 36ea4936e3b254c4d107599bf5c5d0e115c94403.
3/3 unittest groups passed: 7,168 metadata cases, 1,512 schedule cases,
and actual SM80 generator output comparison (exactly 3 extra MoE
instantiations and no selector change). The CPU model shares the BF16
conversion helper; it tests metadata/layout, not CUDA numerics.
Removing the new device branch and template parameter recovers the
previous template source byte-for-byte. Full host suite, CUDA compilation,
compute-sanitizer and full-model tests are not run.

Fresh pinned-upstream rebuild required; same image on every node.
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_marlin_meta_warp.py --shapes 512x256 1536x256 --rows 1 5 8
```
Substitute actual local shapes and expert count. GPU gate requires
candidate selection (no silent fallback) and checks W13, activation-QDQ,
W2 and final MoE raw bits, varied inputs/routes/weights on graph replays,
lock reset and component graph timings. Then qualify with sanitizer and
real model. First match integrated all-off to venv5; only then append
`--marlin-meta-warp` to the same Spec4 Marlin-QDQ configuration.
Launch policy isolates it from other candidates; reprofile memory.
Record selection/occupancy and 4K/32K/1M TTFT, TPOT, acceptance, exact
outputs/logprobs and capacity. Do not adopt on any unexplained mismatch,
regression, or absent measured gain. Official native MXFP8 vs Marlin
baseline parity remains a separate audit.
