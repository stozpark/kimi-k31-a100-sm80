# Stock SM80 recurrent KDA V-tile experiment

Status: SOURCE_IMPLEMENTED / CPU_POLICY_AND_OWNERSHIP_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.
Base f3af2f5d53adaa917e0fd307ad0c333df95e327b.

Stock fused-gate C1 uses BV=4, one warp and four pipeline stages for
H<=48; its schedule comment says it was tuned on GB300. The actual
stock recurrent kernel, not the experimental two-stage KDA verify,
repeats Q/K normalization, gate and beta calculations across disjoint
V-row CTAs. Larger BV reduces the number of repeated CTA instances
without changing the mathematical recurrence, FP32 state or slot
ownership. It trades reuse against available parallelism, register
pressure, spills and possibly a different compiler reduction layout.

| Local H | BV4 stock CTAs | BV8 CTAs | BV16 CTAs |
| --- | ---: | ---: | ---: |
| 6 | 192 | 96 | 48 (screened out) |
| 12 | 384 | 192 | 96 |
| 24 | 768 | 384 | 192 |
| 48 | 1536 | 768 | 384 |

At a fixed H, the count of redundant per-CTA gate and Q/K calculations
is halved or quartered. This is a schedule count, not an instruction,
HBM byte or latency estimate. State bytes and recurrence FLOPs per V
row do not decrease. The 96-CTA floor is only a heuristic for the
108-SM A100; there is no speed prediction or occupancy guarantee.

New flag --kda-stock-vtile stock|8|16. Stock (default) leaves BV,
num_warps, num_stages, inputs, state indices and outputs unchanged.
Eligible SM80 Spec4 C1 FP32 state BF16 Q/K/V, exact same gate eligibility
as the cache-hint experiment, stock BV4 and >=96 candidate CTAs only.
Explicit component requests reject unsupported shapes, serving falls
back. Cache hints must remain stock; launcher rejects mixed experiments.
The full Triton recurrence body is byte-for-byte unchanged. All V rows
are disjoint even with repeated destination slots at N=1. The compiler
may nevertheless change reduction layout: GPU bitwise gate is mandatory.
No numerical parity or official runtime claim.

CPU execution: two unittest groups passed, 108 dispatch cases and
1,176 symbolic ownership/write-order cases. Exact tested helper blob
b7b0bab0fa9e408d0c23c25cb6b3ce74a14d22b5; test blob
d2169fa79d732aa0c94a8ea12fdae9d72bc909c6. This is not an execution of
the actual recurrence, CUDA, the full launcher or model.

After fresh isolated build and all-off qualification against venv5:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_kda_stock_cache.py --experiment vtile --heads 6 12 --layers 24
```
The component script exercises full output/state bits (including padded
and unused slots, invalid/duplicate indices, changing inputs, eager and
persistent graph replay), plus paired multi-layer timing. A device
resource failure or any state/output mismatch is a rejection, not a
reason to relax tolerance. Collect register/spill data and real dispatch
logs. Run actual TP8 PP3/4 paired 4K/32K/1M full-model benchmarks,
acceptance and quality checks. The candidate launcher disables startup
plan and estimates CUDA graph memory; set VLLM_ENABLE_STARTUP_PLAN=0
and VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 on the matched stock
control as well to isolate the candidate. Also compare that control
to unchanged venv5; no promotion without end-to-end net gain and no
capacity/quality regression. No GPU or model accessed in authoring.
