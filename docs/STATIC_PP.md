# SM80 static NCCL pipeline transport (experimental)

## Contract and motivation

Base: `optimization/sm80-fused-moe-kda` plus the opt-in Nsight launcher.
User-reported 3-node TP8 PP3 C1 results: 12.48 tok/s at 4K and
12.29 tok/s at 32K with spec4-dual-fusion. The approximately 113 ms median
ITL is NOT a measured NCCL-only latency. Actual acceptance counters and
distributed traces are required before attributing the bottleneck.

The new transport is disabled by default. It removes per-step Gloo object
metadata for bounded, one-request PP transfers by using the scheduler's
actual unpadded row count. The receiver's tensor keys, dtypes and trailing
shapes are exchanged once at model load. Stage-specific residual shapes and
DSpark auxiliary hidden states are included. Unsupported configurations
fail at startup; no unilateral fallback once a peer expects a fast transfer.

- `--pp-static direct`: issue NCCL P2P for each field, with persistent receive
  buffers and per-field TP all-gather directly into the model graph buffers.
- `--pp-static packed`: one byte packet per PP edge per TP rank, one local TP
  all-gather when required, then unpack into persistent buffers. Preserves
  bit patterns, including mixed dtypes. Extra copy/zero kernels can lose to
  direct, so measure both.
- `--pp-static graph`: reuse the packed wire protocol; capture each supported
  row count on dedicated raw NCCL edge communicators and a dedicated TP
  gather communicator. Send replay is fenced before reuse; receive-side
  graph includes NCCL receive, TP all-gather and unpack, on a side stream.
  A startup replay with changed bytes checks every edge and width.
- `--pp-fused-pack`: optional one-launch Triton packing/unpacking for packed
  or graph mode (up to 16 fields per edge). Alignment holes are zeroed in
  the pack kernel; tile ranges avoid empty CTAs. Reference copies stay available.
- `--pp-pack-sampled`: optionally combine sampled tokens and counts into
  one NCCL broadcast. Draft proposals remain a separate broadcast because
  they are produced later. Receive packet ownership is per pending step.
- Large prefill and other batches outside the row guard use stock NCCL
  tensor-dictionary send/recv. Zero-token steps perform no fast transfer.

C1, SM80, TP8/16, PP>1, DP/DCP/PCP=1, non-sequence-sharded PP, text-only.
Adaptive verification, prompt embeddings, pooling and sleep/reload are not
qualified. Launch every rank with the same flags and image. Do not change
the process group protocol on a subset of ranks.

The existing CUDA Graph model replay is retained. Only explicit `graph`
transport captures NCCL P2P and receive reconstruction; the send pack is
outside the graph (model output addresses can vary), and sampled/draft
broadcasts stay outside the communication graph. Dedicated NCCL comms add
memory and startup cost; startup-plan reuse is disabled for static modes.
Do not force graph mode if the real distributed parity test hangs or fails.
See [NVIDIA NCCL CUDA Graph requirements](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html).

## Build a separate image

```bash
git fetch origin
git switch optimization/static-pp-sm80
git pull --ff-only
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-static-pp
bash scripts/build_sm80.sh ./vllm-static-pp kimi-k31-sm80:static-pp
```

Distribute the exact patched image to every node. Do not replace the working
dual-fusion image. The overlay manifest pins the worker base blob and includes
the new transport module. Check installed bytes and hardware on each node:

```bash
python scripts/verify_runtime.py --gpu
```

## Mandatory synthetic GPU parity test

Inside the patched runtime, use a dedicated idle allocation and the same
node rank, head and private network interface as serving. Example TP8 PP3:

```bash
export NCCL_SOCKET_IFNAME="$IFACE" GLOO_SOCKET_IFNAME="$IFACE"
torchrun --nnodes 3 --nproc-per-node 8 --node-rank "$RANK" \
  --master-addr "$HEAD" --master-port 29499 \
  tests/gpu_sm80_static_pp.py --tp 8 --pp 3 --graph --mode all --fused-pack
```

Four nodes TP16 PP2: use `--nnodes 4 --tp 16 --pp 2`. Four nodes TP8 PP4:
use `--nnodes 4 --tp 8 --pp 4`. Use a free rendezvous port and run once
on every participating node with distinct node rank. Require
`STATIC_PP_PARITY_PASS` (all five variants), no timeout or rank failure.
The test exercises varying rows, TP-split and non-split fields, mixed
dtypes, non-contiguous sends, a stock prefill fallback, zero-token steps,
packed sampled broadcast ownership, graph-captured P2P/gather/unpack and
local model graph-input replay. It does not certify full-model quality.

For a synthetic PP-only round-trip comparison append:

```bash
--bench-iters 100 --bench-repeats 3 --out reports/pp-round-trip.json
```

The test accepts `--hidden-size`, `--residual-blocks` and `--aux-counts`
for each receiving stage. Use measured model schemas; defaults are small
synthetic fields, including an artificial odd-size field for parity. The
probe includes completion broadcasts but excludes target/draft compute,
so its latency is NOT the full model step. Do not subtract it blindly
from measured ITL. Timing schema v2 separates transport from sampled
broadcast with four matched arms and includes the stock graph-input copy.
See [PP_TRANSPORT_EVIDENCE.md](PP_TRANSPORT_EVIDENCE.md) for the corrected
protocol and raw topology probe. The historical combined timing is not
comparable to the new timing schema.

## Serving ablations (same layout, image, model/draft, memory and graph)

Keep the actual previous context, memory budget, batch tokens, PP partition
and network configuration. Example 3-node C1 spec4 with row limit 5:

```bash
python scripts/target_profiles.py --profile spec4-dual-fusion -- \
  --layout 3n-tp8-pp3 --rank "$RANK" --head "$HEAD" --iface "$IFACE" \
  --model "$MODEL" --draft "$DRAFT" --context "$CONTEXT" \
  --mem "$MEM" --batch-tokens "$BATCH_TOKENS" --text-only \
  --pp-static direct --pp-static-rows 5 --run
```

Run these independently, on all ranks:
1. `--pp-static off` (same-image dual-fusion control).
2. `--pp-static direct --pp-static-rows 5`.
3. `--pp-static packed --pp-static-rows 5`.
4. `--pp-static packed --pp-static-rows 5 --pp-fused-pack`.
5. `--pp-static graph --pp-static-rows 5`.
6. `--pp-static graph --pp-static-rows 5 --pp-fused-pack`.
7. Winning mode plus `--pp-pack-sampled`.

For a quick performance screen after parity, compare control, direct,
packed, and graph+fused at 4K; refine graph/pack and sampled broadcast
ablations only for promising candidates. Require `SM80 static PP NCCL graph
capture ready` when testing graph mode, in addition to send/recv selection.

Each change requires a controlled restart. Inspect all participating workers'
logs: `SM80 static PP enabled`, `SM80 static PP send selected` and
`SM80 static PP recv selected` on the appropriate stages. Do not call a
startup-only or fallback-only run a fast-path measurement.

Run the existing benchmark against each ready, idle server, after warmup:

```bash
python scripts/profile_bench.py --model "$MODEL" \
  --label pp-direct-4k --context 4096 --output 512 --spec
python scripts/profile_bench.py --model "$MODEL" \
  --label pp-direct-32k --context 32768 --output 512 --spec
```

Use a fresh label for every case. Confirm 3 complete repetitions, median
and p95 TPOT, TTFT, real `num_drafts`, `num_draft_tokens`,
`num_accepted_tokens` counter deltas and acceptance length, not the ratio of
median ITL to median TPOT. A short prompt still needs output room in the
server context limit. Compare real coding prompts separately; random prompts
are not representative acceptance evidence.

Before promotion, test eager/graph outputs against the same stock PP path,
non-spec and spec4, changing rejection positions, repeated requests,
cancellation/reuse, long context, tool calls and sampling quality. Keep all
failures in the report. A successful synthetic transport test is not a
substitute for full-model validation.

## Profiling and limitations

Use the inherited `--nsys-output` option only in a separate debug run.
It wraps each node's process in Nsight Systems and enables the pinned
CUDA profiler config. The server's /start_profile and /stop_profile
endpoints are for dedicated local development only; use a bounded decode
capture and inspect every node. Profile overhead changes wall-clock
performance; benchmark with profiling disabled. Compare kernel timeline
and CPU Gloo metadata calls; do not add durations across overlapping GPU
streams/ranks to claim critical-path savings.

The committed CPU reference helper and CPU test were copied byte-for-byte
(Git blob hashes verified) and executed on PyTorch 2.10 CPU: 2 tests pass,
including all TP8/16 x rows 1..8 cases, bitwise reconstruction, padding,
noncontiguous sources and persistent address checks. This does not test
Triton or NCCL. No A100 or full model is available to the authoring
environment; no CUDA build, distributed parity test, full-model run, or
speedup has been measured.
This is a source-integrated candidate, not a production-qualified release.
Fallback to `--pp-static off` (and the known working image if needed).

## Eager large-row PP overlap (2026-12-11)

New independent, default-off experiment:

```sh
--graph eager --seqs 1 --text-only --pp-static overlap --pp-static-rows 4096
```

Keep the same model, TP8/PP3 or PP4, batch-token limit, precision, and
all other qualified serving parameters. The overlap row limit must be
9..16384 and <= max_num_batched_tokens. This first experiment excludes
static sampled packing, fused packing, EP, adaptive verification,
DP/PCP/DCP, sequence-sharded tensors, position relay, connector modes
and graph execution. Existing launcher restrictions on combining static
PP with experimental indexer sharding/paged prefill remain. Do not
interpret this as a combined fast-path qualification.

The pinned engine already has a batch queue of at least PP size; it
already schedules forward work in order. Its GPU worker waits device
send handles before the next forward to protect model-owned output
storage. This change targets that barrier, not the scheduler or KDA
state update order. For C1 batches of 9..limit rows and no speculative
tokens in the current SchedulerOutput, all stages select the same
metadata-free variable-width transport. Smaller and unsupported
batches use stock transport. Startup checks the mode/rows/pack options
across the SM80 world, including disabled peers, and exchanges each
stage's exact receiver field schema.

A sender packs exactly the same flattened TP shard (or unsplit field)
bytes into one of two independent uint8 slots on the model stream.
The dedicated send stream waits for the pack and sends on an independent
two-rank raw NCCL edge communicator. Record the completion event on
the send stream; wait on that slot's event before its next reuse, not
at the beginning of the next forward. The receiver posts P2P on a side
stream after prior model-stream work, then waits on the receive event
at the existing lazy tensor access boundary. TP all-gather and unpack
run on the model stream. The model reads persistent inputs only after
reconstruction. On a stock transition, the worker orders pending
snapshot sends on the main stream before using stock transport.
Shutdown drains and synchronizes before destroying the communicators.
The stock sampling/broadcast protocol, forward order, KDA recurrent
updates, tensor dtypes, TP partitioning and model arithmetic remain.

Buffer capacity is the maximum packed wire size over all allowed
row counts, not merely the packet at max_rows. A tensor whose element
count is divisible by TP is split; other tensors are sent whole.
The divisibility pattern repeats modulo TP and size grows monotonically
within a residue class, so evaluating the last TP row counts suffices.
For a wire capacity C, a sending edge reserves 2*C bytes; a receiving
edge reserves C + TP*C bytes, excluding existing persistent model
buffers and communicator allocations. A middle stage may own both.
This is a conservative bound, not a measured model memory cost.
The buffers are allocated at model load and startup memory-plan reuse
is disabled. Recheck 1M context capacity; do not reclaim existing
KV/cache allocations to make this experiment appear successful.

Concurrency safety: NVIDIA's NCCL 2.26+ implicit launch ordering still
requires consistent host-side ordering across devices; CUDA runtime
and driver >=12.3 are needed for overlapping communicator kernels.
See the official [communicator guide](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2276/user-guide/docs/usage/communicators.html)
and [environment variable reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
The launcher explicitly sets NCCL_LAUNCH_ORDER_IMPLICIT=1 and
NCCL_LAUNCH_RACE_FATAL=1 before communicator initialization. The new
transport checks CUDA build version, matching raw/PyTorch NCCL >=2.26,
and a single mapped shared libnccl instance; startup runs a raw wire
check at 9 and max_rows. These are necessary gates, NOT a proof that
all real-model NCCL launches are deadlock-free. The actual CUDA runtime,
driver and NCCL implementation, host ordering, model auxiliary
streams, mixed stock transitions, sample broadcasts and cancellations
must be qualified on target. Do not simply delete the original send
wait while sending directly from model-owned tensors.

CPU evidence: 9/9 actual tests passed on PyTorch 2.10.0+cpu. Source
blob a8de3b90f5e3356c2de233ec4565ee1817f3b9e5, inherited layout blob
9971e1e6679f2f5eda9ad458086ea6691a68e44a, and test blob
389824109765816341c8f658f7f586d445989eb9 match executed files.
The tests exercise the actual host ring and pack/unpack helpers,
capacity vs exhaustive rows across 60 random schemas, mixed dtypes
and signed-zero/NaN payloads, source overwrite, event ordering,
late consumption and stock transitions. CUDA events/streams and
NCCL are mocked in dispatch tests. No GPU or full model was available.

GPU qualification, patched runtime, with an external timeout:

```sh
PYTHONPATH=overlay python -m unittest discover -s tests -p test_sm80_pp_overlap.py -v
NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_LAUNCH_RACE_FATAL=1 \
  timeout 600 torchrun --standalone --nproc-per-node=6 \
  tests/gpu_sm80_pp_overlap.py --tp 2 --pp 3 --max-rows 4096
```

The single-node 6-GPU test is only a component test. Repeat using
actual TP8/PP3 and TP8/PP4 multi-node torchrun on the target network.
It stresses ring wrap, odd and maximum row counts, arbitrary BF16/FP32
bit patterns, immediate source overwrite, intermediate-stage relay,
and transitions to 1..8-row stock P2P. It compares three modes:
stock, the same packed protocol with serialized sends, and overlap.
All ranks must pass exact wire bytes, not just a throughput test.
The GPU test is implemented but has not been executed here.

Real-model qualification: first verify stock A/A in eager mode,
then compare stock and overlap on identical prompts/checkpoint/image
with identical NCCL launch-order environment for an isolated transport
comparison. Keep separate results for the original known-working
baseline with its original NCCL settings. Check all PP stage
intermediate tensor bytes (where deterministic), final logits, greedy
tokens, KDA/cache state, prefix reuse, short final chunks, speculative
decode transitions, repeated requests and abort/reuse. Run bounded
Nsight Systems captures to measure real compute/send overlap and
critical-path idle time, including sampling broadcasts. Measure
unprofiled cold-prefill TTFT/prefill tokens per second at 32K, 128K,
256K and 1M-context-compatible prompts, with the same output budget,
then measure decode and 1M startup memory. The synthetic compute
benchmark is not a model speedup prediction.

Ideal per-stage time changes from C_compute + T_send to roughly
max(C_compute + T_pack, T_send), only if scheduling and resources
permit overlap. Packing, TP reconstruction, extra buffers, network
contention and existing sampled-token synchronization can erase the
gain. If NCCL initialization/ordering, exact outputs, capacity, or
latency regress, keep --pp-static off. No measured TTFT or decode
improvement and no production qualification is claimed.
