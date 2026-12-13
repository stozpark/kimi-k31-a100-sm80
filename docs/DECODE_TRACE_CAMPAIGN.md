# Production decode trace campaign (2026-12-13)

Base 79a2d8ca03958b6d24269d62366de2ced687730f. Status: HOST_TOOLING_TESTED /
REAL_TRACE_AND_GPU_UNQUALIFIED. No new inference kernel, serving
flag, graph, precision, TP/PP, or stable venv5 change.

## Why this precedes further kernel work

The measured 34.18 tok/s TP8 PP3 and 31.82 tok/s TP8 PP4
Marlin-QDQ baselines need 9.26 and 11.43 ms/token reductions,
respectively, to reach 50 tok/s. The available records do not
identify the current graph-mode allocation of that time.
Earlier eager NVTX scopes and median TPOT times mean acceptance
are not measured PP communication or verify-cycle latency.
Do not revive rejected MMA, static PP graph+pack, or cross-node TP
experiments without current critical-path evidence. The previous
prefill follow-up targets TTFT, not this decode gap.

## Capture an actual production graph run

Use the known-working model/draft/flags and layout on a dedicated
server, in a fresh isolated image/process, and retain --graph decode.
The existing launch.py --nsys-output wraps each node with
--cuda-graph-trace=node and bounded CUDA Profiler API capture.
Do not enable eager Marlin tracing, window profiling, or other
candidate flags in this control. Save image/source digests, full
effective config, driver, GPU and NVLink/IB topology, logs and
unprofiled acceptance/TPOT separately. Use no uncontrolled prefix
reuse and no concurrent requests.

The new capture_decode.py calls the pinned upstream profile API
(start_profile with delay/max iteration overrides, then one
completions request, finally stop_profile). This avoids extra
benchmark probe requests accidentally using the capture budget.
Provide a JSON file containing the real request payload with
one prompt token-ID array, model, max_tokens, add_special_tokens
false, ignore_eos true, and the same sampling parameters as the
control. Keep n and best_of at one. No logprob/returned-ID
serialization. Use actual representative workload IDs, not arbitrary
token IDs chosen to improve acceptance. The driver sets streaming
and final usage reporting, hashes the effective request, checks
actual server input/output/total usage and complete SSE termination,
and explicitly stops the profiler on failure. It does not print
generated text or credentials.

Example, after launching all nodes with the existing --nsys-output
and known-working graph flags, warming up separately if desired:

```sh
python scripts/capture_decode.py --exclusive-server \
  --request reports/request-4k.json --label stock-4k \
  --delay-iterations 8 --max-iterations 20 \
  --out reports/stock-4k-capture.json
```

Delay 8 is an initial short-prompt choice, not proof of capture
phase or sufficient output length. Choose delay and request length
from actual scheduler behavior and confirm completed decode ranges
on EVERY worker. For longer inputs use a matching larger delay.
Do not interpret profiled request wall time as serving throughput.
This driver assumes the pinned SSE format, one JSON data line per
record, and the pinned profile endpoints; only mocked HTTP tests
were run. Keep sampling unchanged and profile the same input on
each arm; request hash is not proof of model output identity.

## Offline, per-node/per-device trace analysis

After the capture is finalized, export each node's report locally:

```sh
nsys export --type sqlite --output stock-node0.sqlite stock-node0.nsys-rep
python scripts/decode_trace.py inspect stock-node0.sqlite \
  --out reports/node0-inspect.json
```

Repeat on all three/four nodes. The inspect report lists kernel
activity extents and pinned worker execute_context/generation NVTX
enqueue ranges with serialized process IDs. Use Nsight timeline
and these ranges to choose an interior local interval containing
only the same sustained C1 decode workload, with GPU work fully
captured and at least two completed decode enqueue ranges on every
worker. Avoid prefill, graph capture/setup, teardown, and partial
tail. CPU NVTX ranges are not GPU execution/completion boundaries.
Verify actual graph replay in the timeline; the tool does not
independently prove that a capture contains graph launches.

Create a manifest JSON with tp=8, pp=3 or 4, and a nodes array.
Each entry has node (zero-based), sqlite (path relative to manifest
or absolute), start_ns, end_ns (the chosen LOCAL SQLite timeline
bounds, integer nanoseconds). All nodes must be represented exactly
once. Use the actual paths and bounds from the inspected trace,
not invented timestamps. Then run:

```sh
python scripts/decode_trace.py report reports/decode-manifest.json \
  --out reports/decode-breakdown.json
```

Read-only SQLite access; explicit required schema validation.
Known tables: CUPTI_ACTIVITY_KIND_KERNEL, StringIds, NVTX_EVENTS,
optional MEMCPY/MEMSET activity. Reference NVIDIA's Nsight Systems
Post-Collection Analysis Guide:
https://docs.nvidia.com/nsight-systems/AnalysisGuide/
The actual runtime's export schema may differ. Unsupported columns
raise rather than generating a fabricated result. The tool rejects
missing/duplicate nodes, incomplete TP8 device/process coverage,
missing or non-C1 overlapping iteration annotations, and fewer than
two full decode enqueue ranges per worker. This is a phase sanity
check, not a full causal DAG or automatic identification of the
correct analysis interval. A user-selected window can still contain
residual asynchronous work or capture gaps.

Per-device sweep partitions each selected interval into union of
captured activities, no captured activity, single-category exclusive
time, and cross-category overlap. It also reports per-category
summed duration and union, same-category parallelism, number of
boundary-clipped events, and original demangled names ranked by
summed duration. Kernel-name classification is intentionally narrow:
routed/dense Marlin, custom AR, NCCL P2P/AR/other, DSA score/top-k
hints, KDA recurrence and DSpark Markov, copies and memset.
Unmatched names remain unclassified. No inference that NCCL P2P
is necessarily PP, NCCL residence is wire time, or that a gap is
proved hardware idle. Graph node activities can overlap. Do not
sum category unions across GPU devices or PP stages, or compare
absolute clocks across nodes. The tool cannot assign W13 vs W2
or draft vs target from kernel names; use detailed graph/launch
correlation and separate eager diagnostic scopes for that question.
Other activities not in the supported tables are not counted.

## Decisions based on the resulting evidence

1. If routed Marlin dominates exclusive GPU work, qualify already
   implemented candidates against the matched graph/bitwise/resource
   gates before any more micro-kernel development. W13 and W2 need
   separate attribution first.
2. If NCCL/AR residence or no-captured-activity gaps dominate,
   inspect stream dependencies, matching send/recv, host synchronization
   and PP stage ordering before changing topology or communication.
   Long NCCL kernels may be waiting for peers.
3. If DSA score/top-k or KDA dominates on live contexts, use existing
   exact component tests at the measured verification rows/context.
4. Measure uninstrumented matched A/A, then A/B, acceptance and
   TPOT. No promotion from trace shares alone. Preserve 1M capacity
   and quality. Do not use unverified graph-clock alignment to claim
   a global critical path or a calculated 50 tok/s winner.

## Actual host verification

Executed 8/8 unittest groups locally:
- test_decode_trace.py 5/5, using real temporary SQLite files
  with a synthetic three-node/24-device trace, interval clipping,
  overlapping categories and same-category overlap conservation,
  read-only protection, missing lane/node/phase rejection,
  and narrow name classification.
- test_capture_decode.py 3/3, using mock HTTP response streams,
  exact prompt hash, server usage checks, incomplete stream rejection,
  and stop_profile in both success and failure paths.

Local executed files match these Git blobs:
- scripts/decode_trace.py 2544d3bc053fcbcf98520563391a8d70691f7a90
- tests/test_decode_trace.py fdc683ef60758780aaaacff5c1be6dc8d5df7b2d
- scripts/capture_decode.py 7f070d76dd4adba92c933e02eb3bfd5c464e365f
- tests/test_capture_decode.py 2ba63648face793fd2db05fe337a16a228cea2dc

No actual Nsight report, A100, nvcc, nsys or serving endpoint is
available in the authoring environment. No device trace, real HTTP
request, new speed/quality measurement, complete host suite, or
deployment performed. No CUDA overlay or launcher change.
