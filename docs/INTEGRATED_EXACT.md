# Integrated exact SM80 — verification branch

## Scope
This merge combines `exact-context-merge-sm80` and
`exact-latent-ar-norm-sm80`, not the isolated quality-preserving native W13
or adaptive scheduler prototypes. Both original histories are preserved.
The operator's hard requirement is no degradation in inference quality,
latency, throughput, or context capacity. Source integration is not evidence
of those properties. Keep venv5 / its image and launch flags unchanged.

## New independent decode controls
| Experiment | Matched control additions | Candidate additions |
| --- | --- | --- |
| KDA state cache | --fused-kda-verify | --kda-state-cache stream-store (or stream-rw) |
| DSA prep overlap | --pack-dsa | --dsa-prep-overlap |
| Marlin preparation | --marlin-route-align | --marlin-fused-prep |
| Latent AR/RMSNorm | --tp-ar custom --ar-algo 1stage | --latent-ar-norm |

Use the existing spec4-marlin-qdq profile. These are experimental, not
automatic winners. First verify each control against venv5; an altered
control cannot establish a net gain. For latent AR require the actual
vllm_c RMSNorm provider; do not switch providers to obtain parity.
See the three Decode documents and TP8_INDEXER_LONG_CONTEXT.md for
operator-level gates. The integrated launcher rejects combinations of
new Decode experiments and Prefill/PP/indexer diagnostics. Existing
Prefill experiments retain their original flags and guards.

## Build, no deployment
Run in a new environment (not venv5):
```sh
git fetch origin
git switch optimization/integrated-exact-sm80
git pull --ff-only
python scripts/host_check.py --torch-contracts
python -m unittest discover -s tests -p test_integrated_exact.py -v
bash scripts/prepare_upstream.sh ./vllm-integrated
bash scripts/build_sm80.sh ./vllm-integrated kimi-k31-sm80:integrated-exact
```
The reference host test requires Git history for both parents and
`71e9757`, and runs on Linux with loopback interface. Host tests mock
runtime/GPU checks and the final exec only; they are not model execution.
Use identical image digest on all ranks. Before running experimental
flags, execute the unchanged successful operator command (default new
flags off) in the candidate image; compare against the actual venv5
image, not against a reconstructed profile alone. Preserve CUDA, model
and draft revisions, TP8 PP3/4, FP32 KDA, BF16 activations/latent KV,
original MXFP4, acceptance policy, prefix/cache and graph settings.

## Release gate
- Baseline reproducibility: repeated same-image A/A, followed by
  venv5 vs integrated all-off A/B. Same actual token counts, prompts,
  sampling, ranks, hardware, cache state and workload. Record digests.
- Quality: exact greedy token IDs and strict component gates (including
  FP32 score bits and selected IDs, KDA/cache state); matched logprob and
  sampling tests, full model and 1M retrieval. Do not change precision
  or acceptance semantics. A tie in stock A/A is an unresolved gate,
  not candidate success.
- Performance: repeated cold/warm runs; TTFT, TPOT/tok/s, p50/p95,
  actual committed/verified tokens, peak memory/KV budget and startup.
  Require no demonstrated regression and no unexplained mismatch;
  establish measurement noise with A/A first. A single near-zero
  difference does not establish equivalence. If performance cannot be
  qualified, keep venv5 as the serving image.
- Only independently GPU-qualified opt-ins may be considered for future
  combinations. No promotion in this merge.

Reported operator results and rejected configurations are in HANDOFF.md.
