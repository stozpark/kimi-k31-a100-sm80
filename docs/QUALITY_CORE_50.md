# Quality-preserving core candidates (24 GPUs / TP8 PP3)

Status: research prototypes, not production-approved. Original measured
Marlin-QDQ profile and earlier branches remain available. No new GPU
compilation, quality or throughput result is claimed.

## Quality contract

- Same target checkpoint, BF16 activation/KV, MXFP4 expert weights, routing,
  attention rules and FP32 state. Do not skip validation or accept wrong tokens.
- Bitwise component comparisons against the current measured Marlin-QDQ
  control. The native CUDA epilogue and fused RMSNorm may differ in actual
  floating-point rounding; reject the candidate if the strict gate fails.
- History-prefix candidate uses standard probabilistic rejection, not
  synthetic acceptance. Changing width from previous completed history
  alone preserves the theoretical per-position target marginal with correct
  standard rejection. This does not qualify actual PP/KDA/cache handling.
- No claim that the current A100 baseline is identical to the original
  supported-hardware runtime. Compare original checkpoint/runtime where
  available; that comparison remains mandatory for the user's quality goal.
- For each candidate test greedy exact token IDs, logprob bounds (default
  zero, predeclare any nonzero numerical tolerance), stochastic sampling,
  actual reasoning/coding benchmarks, long context, stop/EOS, preemption,
  cancellation, structured generation and rejection/cache rollback.
  Finite tests cannot prove universal equivalence. Do not promote a candidate
  if a material quality regression or an unexplained mismatch remains.

## Implementations

### Native W13 paired final-tile epilogue

New op retains the stock W13 GEMM and its FP32 reduction/BF16 result.
A counter per (route block, paired column tile) is initialized on the
CUDA stream. Only the final split-K writer publishes its completed tile.
The last of two arrivals uses acquire/release atomics to compute SiTU and
per-32 MXFP8 QDQ from both BF16 outputs. There is no spin wait between
partner CTAs. W2 remains unchanged. Keeps W13 scratch; counter memset,
extra register pressure and memory traffic may offset launch savings.
Original op ABI is retained, kernel parameter ABI is extended; rebuild
and reproduce the same-image control. Narrow guarded MXFP4 BF16 TP8
shape, no EP, bias, hooks or LoRA. The prototype has not been compiled.

### TP8 latent all-reduce + RMSNorm

Separate IPC collective op uses the existing registration, graph buffer
and barrier protocol. One CTA per row reduces in absolute rank order,
rounds to BF16 as stock AR does, then uses the stock RMSNorm vector width,
CUB reduction shape and FP32 variance. Requires full node-local NVLink
connectivity, custom AR policy, contiguous BF16 tensors, width 256..8192
divisible by 256 and at most 8 rows. Integrated into LatentMoERunner's
actual allreduce_norm_latent_out path. This is latent RMSNorm fusion, not
a replacement of the full Kimi Attention Residual attention operation.
Fallback on unsupported shapes. The current RMSNorm backend can differ
from the CUDA CUB path; check the real backend and model output.

### Central history-prefix verification

Upstream GPU adaptive verification is intentionally still disabled:
it rejects PP>1 and could diverge on stage shapes. Instead the central
scheduler trims a prefix before the ordinary allocation and metadata
construction, only for decode requests with no outstanding placeholders,
no structured output or encoder input and known anchor position.
Use completed past accepted/verified counts, censored conditional
survival estimates, measured cycle costs and periodic full-width probes.
Do not read current draft token values, logits, confidence or uniforms.
Require C1 TP8 PP3 DSpark probabilistic-standard. Widths 1..configured max
are selection candidates; drafting may still run full width. CPU policy
tests do not certify engine-level activation or lossless cache rollback.
If eligibility is never satisfied, there is no adaptive gain.

## Build and validation

~~~bash
git fetch origin
git switch optimization/quality-preserving-50-sm80
git pull --ff-only
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-quality-core
bash scripts/build_sm80.sh ./vllm-quality-core kimi-k31-sm80:quality-core
~~~

Inside patched A100 runtime (same image on all nodes):
~~~bash
python tests/gpu_sm80_native_situ.py --shapes 512x256 1536x256
KIMI_SM80_TP_AR=custom KIMI_SM80_LATENT_AR_NORM=1 \
  torchrun --standalone --nproc-per-node=8 tests/gpu_sm80_latent_ar_norm.py
~~~
Replace example shapes by actual model local shapes. Run AR tests on each
node. Native test checks W13, activation, whole MoE and changing graph
replay inputs. AR test compares actual pinned RMSNorm output, including
changing values under CUDA graphs. Any mismatch blocks promotion.

Start from the successful spec4-marlin-qdq launch, same model, draft,
context, memory and batch parameters, C1 text-only. Use one of:
- Native: --quality-experiment --native-marlin-epilogue
- AR: --quality-experiment --latent-ar-norm --tp-ar custom
  (control also uses --tp-ar custom, with the new flag omitted)
- History prefix: --draft-mode probabilistic-standard for both arms,
  then candidate --quality-experiment --history-prefix-costs "$CYCLE_MS"
  (comma-separated measured ms for widths 1..spec, nondecreasing).
  Measure on the standard-rejection baseline; do not use median ITL as
  cycle time. No default invented cost curve.

First qualification requires static PP off and other new tuning off.
The launcher refuses simultaneous core experiments. Enable only on
validation endpoints; --quality-experiment is not a quality certificate.

## Sequential token/logprob gate (one cluster)

Capture reference first, stop that server, then launch candidate at
the same URL and compare. Labels should include exact checkpoint,
tokenizer, upstream/image, flags and commit provenance. Use the same
local JSONL of >=8 unique prompt strings; include representative
reasoning/coding, multilingual and long-context inputs.
~~~bash
python scripts/quality_snapshot.py --mode capture --label "$REFERENCE_LABEL" \
  --prompts local-quality.jsonl --snapshot reports/reference.json --output 128
# Stop reference server; start candidate.
python scripts/quality_snapshot.py --mode compare --label "$CANDIDATE_LABEL" \
  --prompts local-quality.jsonl --snapshot reports/reference.json \
  --output 128 --out reports/candidate-quality.json
~~~
The default is exact token ID and top-5 support/logprob equality. If an
original runtime is available, capture its reference too. A snapshot
contains token IDs and logprobs and can expose text; it is local,
created with mode 0600, and must not be shared. The summary report does
not store prompt/completion text. The gate fails on missing coverage,
nonfinite logprobs, early termination or mismatches. Use distinct
reference/candidate endpoints with quality_gate.py if both are available.

## Validation status

Five CPU reference tests actually passed (history censoring, cost/probe,
eligibility, paired completion counting, exact rational standard-rejection
marginal). The committed policy and test blobs match the local executed
files. These do not execute actual CUDA, scheduler integration or model.
Manifest coverage and pinned upstream checked. Full host suite, NVCC
build, real GPU parity, PP3 adaptive integration and quality comparisons
remain unexecuted in authoring environment (no A100/CUDA).
