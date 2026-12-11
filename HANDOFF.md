# Kimi K3.1 A100 SM80 — handoff (2026-12-11)

Repository: https://github.com/stozpark/kimi-k31-a100-sm80
Development branch: `optimization/exact-context-merge-sm80`
Source snapshot before this documentation commit: `e93a28575630efc2d3a7ffd96b54a0257fb6f332`.

## Scope and synchronization status
This handoff is based on inspected GitHub files and prior recorded experiments, not recovery of another chat's local working tree. The previous local directory, uncommitted files, local git log/status/remotes and local HEAD were unavailable in this session. Do not infer that all local work has been pushed. No force push or main merge.

## Existing development
See [detailed implementation and qualification notes](docs/TP8_INDEXER_LONG_CONTEXT.md).
Remote launcher exposes prefill-key-reuse, prefill-dynamic-certificate, prefill-regression-trace, prefill-local-pair, and kda-prefill-plan. Remote test files for dynamic certificate, local pair, GPU prefill sharding and KDA prefill plan were inspected for existence. This is not a fresh full source audit.
- Dynamic certificate: runtime width/tile count, original strict rejection predicate; preserve native fallback.
- Rank-local paired scorer/key reuse: isolated experimental path, no extra sharding collective, shadow first.
- Regression trace: NVTX/Nsight ranges for score, selection, certificate, gather, host wait and repair.
- KDA metadata/store ablations and PP component profiler: default off.

## Recorded validation (not rerun in this session)
Detailed notes report 12/12 dynamic certificate/local-pair CPU tests, 5/5 KDA metadata/store tests, 3/3 component profile tests and 13/13 profiling/planner regressions. These use extracted or mocked CPU paths, not physical A100 kernels.
Reported real-model TTFT (stock vs guarded rows + key reuse): actual 75,481 tokens 14.2 vs 69.6 s; 150,953 tokens 35.6 vs 106.3 s; 978,841 tokens 905.0 vs 889.7 s (small difference, not established gain). Paired TP8 sharding remains FAIL_REGRESSION / NOT_ADOPTED. Known-good decode reported 31.4–31.8 tok/s; actual timing context needs verification.
GPU compilation, actual worker integration, model parity and new performance gains remain unverified.

## Next steps (recommended order)
1. Recover original local checkout; inspect git status/log/remotes, compare local HEAD and untracked source/tests with this remote branch. Commit reviewed missing changes and push fast-forward only.
2. Run isolated rank-local pair and dynamic certificate component gates and regression trace per detailed notes; preserve stock tie/fallback semantics and all precision boundaries.
3. Profile stock cold/warm real-model prefill and separate JIT, all-gather, host waits, fallback and kernel costs. Run KDA metadata/store GPU gate independently.
4. Pursue direct FP8-to-BF16 and certificate fusion only after evidence identifies worthwhile bottlenecks; audit KDA FP32 state fusion for mathematical equivalence. Do not combine unqualified options.
5. Require matched actual context, logits/greedy outputs, state and acceptance checks, memory fit and TTFT/decode A/B before adoption. Keep stable serving settings and experimental defaults off.

## Resume
Fetch this branch, read the detailed notes, inspect existing implementation and tests before editing. Do not assume the remote is a complete copy of the missing prior local workspace.
