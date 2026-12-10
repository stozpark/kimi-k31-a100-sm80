# SM80 exact decode scheduling ablations (2026-12-11)

Base: 298041308bf16ae67e35059fadca4ac1136c24ba on
optimization/exact-context-merge-sm80. This branch adds two independent,
default-off candidates. Keep the previous working server configuration,
model/draft revisions, weights, precision, TP/PP, and sampling unchanged.
No new full-model speed or capacity measurement is available.

## KDA: FP32 state memory hints

The inherited SM80 two-stage KDA already fuses Conv4, SiLU, BF16 rounding,
Q/K L2 normalization, decay/beta, and register-resident FP32 recurrence.
This change does not reimplement those operators or skip speculative
candidate states. Every candidate slot, mask, address, dtype and recurrence
order is preserved. No RecoverSSM/ReplaySSM scheduler or cache-layout change.

`--kda-state-cache stock` retains the prior Triton default.
`--kda-state-cache stream-store` emits the streaming store cache hint
(`.cs`) on candidate state writes. `stream-rw` also selects `.cg` on
the initial state load. These are cache-policy hints, not reductions in
logical state bytes. At TP8 with H=12, D=128, FP32, one state slot is
786,432 bytes (768 KiB). Five candidate slots plus one initial state read
are 4.5 MiB per KDA layer per full Spec4 verification window.
Streaming may improve locality for other data or may evict the accepted
state too early; performance must be measured. No memory-capacity gain
is asserted. The pinned RecoverSSM path does not support this PP>1 setup.

Reference: https://triton-lang.org/main/python-api/generated/triton.language.store.html
and https://triton-lang.org/main/python-api/generated/triton.language.load.html.

## DSA: independent preparation overlap

Existing packed BF16 GEMMs, norms, indexer FP8 insertion, score operator,
Top-k and MLA are unchanged. After the packed input GEMM:

- main stream: Q RMSNorm, packed Q/Indexer-Q projection;
- auxiliary stream: KV RMSNorm, Indexer-K normalization/quantization/cache
  insertion (including clearing the Top-k buffer), output-gate projection;
- join the streams before score and Top-k, then run MLA and output gate.

The existing upstream fork/join utility provides the two events and its
breakable-graph sequential fallback. Auxiliary output storage is marked
used on the main stream. No new collectives, concurrent persistent Top-k
or nested auxiliary-stream execution are introduced by this path.
The original gate overlap remains the default. The new join may delay
indexing if the auxiliary work is the longer branch; there is no guaranteed
speedup. Require actual Nsight/TPOT measurements.

`--dsa-prep-overlap` is restricted to packed SM80 BF16 C1 TP8 PP3/4
text-only DSpark decode graphs, non-EP, stock indexer and PP, no MQA pair.
Runtime guards additionally reject prefill/dummy, unsupported gate
projection, batch-invariant and context-parallel paths. Both experiments
are mutually exclusive in the launcher for initial isolation and require
CUDA graph memory reprofiling. KDA tuning excludes prior fusion plans;
a source-fingerprinted plan must be regenerated after source changes.

## Verification

Local CPU policy tests: 7/7 passed on the exact GitHub blobs
e8bdec5734dadd5f58a2895abceaa73c1f449e3b (policy) and
614e5d56ed6187ac7c85d46bc9688cb92ff2fccf (test). This checks defaults,
eligibility guards, mutually exclusive experiments and environment setup,
not GPU math. No local CUDA/Triton installation or direct repository
checkout was available; the full host check and GPU gates remain pending.

In the patched GPU runtime:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_kda_state_cache.py --heads 12 --width 5
python tests/gpu_sm80_dsa_prep_overlap.py --rows 1 3 5 8
```

KDA compares every output and the full BF16 convolution/FP32 recurrent
cache bitwise against the inherited fused kernel for both SD/DS layouts,
multiple acceptance counts, invalid slots, dynamic lengths and same-graph
replays. The cold-layer timing uses independent state allocations whose
logical accesses exceed 40 MiB. Also rerun the original
`tests/gpu_sm80_dual_fusion.py --op kda` gate against stock and the independent
reference. DSA invokes the real preparation methods with synthetic
projections and an attention sink; compares cache bytes, query/weight
quantization, live FP32 score bits, gate and normalized activations,
including changed slots and padding. It does not exercise full MLA,
the runtime eligibility branch, TP collectives, or complete model output.

For serving, use the original known-working launch command and change
only one flag per run: first `--kda-state-cache stream-store` or
`--kda-state-cache stream-rw` with `--fused-kda-verify`, then separately
`--dsa-prep-overlap` with `--pack-dsa`. Confirm the new path selection
in logs, compare actual 4K/32K/1M live contexts (same input and output
lengths), p50/p95 TPOT, acceptance counters, memory and model parity.
No production promotion before the GPU gates and a measured net gain.
