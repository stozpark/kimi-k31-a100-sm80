# PP transport evidence isolation (2026-12-13)

Base 820a49a14255af5e0df0c54183615977ffed00cc. Status: HOST_CONTRACT_PASS /
DISTRIBUTED_GPU_UNQUALIFIED / NO_RUNTIME_CHANGE.

## Evidence and scope

Keep measured venv5 TP8 PP3/PP4 Marlin-QDQ unchanged. The previously
tested static graph + fused pack combination gave 33.33/31.24 tok/s
and a KV capacity reduction (244K -> 215K in the reported run);
do not revive that combination without new evidence. The earlier
16-rank NCCL probe measured whole-group All-Reduce (14 KiB p50
93.9 us, 64 MiB 5.6 ms per operator report); it did not measure
the actual eight PP lane pairs on one adjacent edge. Neither those
numbers nor ITL are PP-only latency.

Source inspection of pinned vLLM
a6e87997b5ae45214ec82fc8809ea1ed859579a3 identified the following
costs in the stock graph path:
- parallel_state.py isend_tensor_dict/irecv_tensor_dict: serialize
  per-field metadata, CPU Gloo size/object transfer, allocate
  receive tensors, P2P shard per divisible field, TP reconstruction.
- gpu_worker.py: wait outstanding device sends before the next
  forward; CPU metadata handle is retained by the coordinator.
- gpu/model_runner.py: copy each received field into the existing
  persistent graph-input buffer only when data pointers differ.
- gpu/pp_utils.py: sampled tokens/counts and draft proposals
  broadcast on a side stream; drafts remain a separate operation.

These are source mechanisms, not measured shares of current TPOT.
The existing static direct mode already targets metadata and the
persistent-input copy. No new runtime PP variant is introduced.

## Repair the existing PP test

Old synthetic timing compared stock dictionary + normal sampled
broadcast with static transport + packed sampled broadcast. It
omitted the stock graph-input copy, waited the stock metadata
handle in the timed loop, and omitted the separate draft broadcast.
A result could not isolate the transport change.

Timing schema v2 in tests/gpu_sm80_static_pp.py now tests the four
arms within each static mode and rows:

| | Normal sampled broadcast | Packed sampled broadcast |
| --- | --- | --- |
| Stock dictionary transport | stock-normal | stock-packed |
| Existing static transport | static-normal | static-packed |

The same persistent receiver copy as the pinned model runner is
included in stock. Wait device handles only as the worker does.
The same separate draft broadcast and output shapes are included
in all four synthetic arms. The default Spec4 sets sample length
1 for row 1, 5 otherwise, and 4 draft slots; the synthetic test
always issues the draft broadcast even when actual serving would
omit it. All arms use the main stream for the serial completion
dependency; actual serving uses a side stream. Static buffers and
communicators remain allocated even when timing the matched stock
arm. This is not a graph-model ablation or true model memory result.

Run untimed input/broadcast checks for each arm, keep the existing
varying-shape/graph input parity checks, then warm the arm and time
serial loops without per-step CPU barriers. Report each rank's
elapsed wall time per round trip, take the slowest rank in each
repeat, retain paired deltas (transport under each broadcast,
broadcast under each transport, interaction). Four repeats give
balanced arm positions and directed adjacent-arm pairs. These are
within-repeat mean times, not per-step p95. Never add cross-rank
times or independently measured phase durations.

Wire accounting reports the original flattened TP split condition,
per-field BF16/int32 full and wire bytes, 16-byte aligned packet
size, number of direct vs packed P2P/TP-gather calls, stock
receiver copy bytes (payload, not read+write transactions).
This is source-derived shape arithmetic, not measured traffic.
The test's default schema still includes an artificial odd field
for parity stress; --model-schema excludes it and requires
explicit hidden size, PP-1 residual-block counts and aux counts.
Read actual receiver schemas from the running model/partition
before supplying those dimensions. It does not auto-discover
checkpoint shapes or establish that user-entered shapes are correct.

For a low-cost screen, do not start with failed graph+fused pack.
Run the existing direct mode on the actual allocated topology and
use the model dimensions from the operator's logs/config:
```sh
torchrun --nnodes "$NODES" --nproc-per-node 8 --node-rank "$RANK" \
  --master-addr "$HEAD" --master-port "$FREE_PORT" \
  tests/gpu_sm80_static_pp.py --tp 8 --pp "$NODES" --mode direct \
  --max-rows 5 --spec-width 4 --graph --model-schema \
  --hidden-size "$HIDDEN" --residual-blocks $RESIDUAL_BLOCKS \
  --aux-counts $AUX_COUNTS --bench-iters 100 --bench-repeats 4 \
  --out reports/pp-direct-isolated.json
```
All ranks must use identical settings and a fresh isolated
allocation. If true model schema is unavailable, use the
synthetic parity test without --model-schema and do not call
its results model-shape evidence. Use actual known-working
NCCL/Gloo interface, image and network settings. `--graph`
here tests local persistent receive input replay, not full
model capture. Existing static modes and launch defaults unchanged.

## Raw topology probe

scripts/pp_topology_probe.py separates local NCCL TP8
All-Reduce, local TP8 All-Gather, and eight concurrent P2P
ping-pong lane pairs for each adjacent-node edge. It creates
all groups in the same order, checks rank/host mapping,
requires SM80 and validates simple payloads before timing.
Use identical NCCL settings and isolated nodes, no checkpoint:
```sh
torchrun --nnodes "$NODES" --nproc-per-node 8 --node-rank "$RANK" \
  --master-addr "$HEAD" --master-port "$OTHER_FREE_PORT" \
  scripts/pp_topology_probe.py --pp "$NODES" \
  --sizes 14336 57344 114688 1048576 --iters 100 --repeats 4 \
  --out reports/pp-topology.json
```
The sizes above are a diagnostic sweep, not observed PP packet
sizes. Use the per-field/packed wire sizes from the schema report
for follow-up. All-Reduce uses full BF16 buffer bytes per rank,
All-Gather uses input shard bytes (8x output), and P2P uses
bytes per lane per direction. Separate two-rank communicators
and serial ping-pong differ from the serving PP communicator,
and this measures elapsed host+GPU time, not wire-only latency
or CustomAllReduce. Do not divide RTT by two and label it one-way
or sum edges to infer real TPOT. GPU execution remains untested;
distributed errors may require terminating the test allocation.

## Actual verification and decision

Local Python tests 4/4 passed: 1,152 wire schema arithmetic
cases, balanced four-arm order, factorial paired deltas/rejection,
TP8 PP3/4 topology grouping. Actual exact source blobs:
- scripts/pp_transport_evidence.py 42423eed0aeb2af253eac70ade0d2d361c8c592d
- tests/test_pp_transport_evidence.py a572c099ca06a427df1b875fd73585f0d753cd0e
- scripts/pp_topology_probe.py b082d04bc2aea1f44de4e58aaaf10103fee613e5
The last file was syntax-compiled and --help executed locally,
not run with NCCL. Existing distributed GPU harness modified
and reviewed at source level, not executed. No A100, NCCL
measurement, new runtime performance or parity claim.

Select the next runtime work from actual isolated and production
graph evidence. If the measured direct transport is not a winner
with normal sampled broadcast, do not stack it with another flag
to manufacture an improvement. If only sampled packing wins,
isolate its eligibility and actual graph-side dependencies before
considering activation. Any candidate still needs the complete
matched C1 4K/32K/1M quality, acceptance, latency and capacity gate.
The stable branch and all overlay/runtime files are unchanged.
