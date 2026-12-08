# SM80 dual-fusion review (2026-12-08)

Reviewed ecbdf0a6e05f90f141934771499fb9e40f1a792e against the pinned upstream
a6e87997b5ae45214ec82fc8809ea1ed859579a3, including cache metadata, Marlin repack,
activation and QDQ semantics, launcher and synthetic GPU harness.

## Findings and changes

| Priority | Finding | Change |
|---|---|---|
| P1 | Native KDA CUDA null slot 0 was not excluded; padded requests could mutate it | Skip null/negative/out-of-range explicit slots; zero the output at bos; regression includes 0 |
| P1 | Stock packed recurrent KDA and update convolution did not check upper slot bounds before dereference | Add checks and zero invalid live rows without cache writes |
| P1 | Captured spec tensors may contain trailing unused tokens | Use staged full request metadata in all-spec path and clear trailing padded output in last request CTA |
| P2 | Sigmoid-derived tanh loses precision near zero | Match stock tanhf expression and keep BF16 boundary |
| P2 | KDA prepared T as a compile-time constant | Runtime T with do_not_specialize; guard inner strides |
| P2 | Synthetic 64 expert weight bank could fit in A100 L2; stock benchmark repeatedly allocated zeroed lock workspace | At least 96 MiB unique selected weight bytes across independent allocations, reuse Marlin workspace, require hot and cold wins |
| P2 | Previously selected config could be used for unmeasured shapes/routing | Fingerprinted JSON plan limits dimensions, local/global expert count, top-k, QDQ, TP/EP, KDA heads/window/requests/layout |
| P2 | Original timing harness did not compare output across graph replays with changed acceptance and metadata | Independent PyTorch KDA recurrence and conv-cache reference; change acceptance, lengths, padding and state table after capture |

No physical GPU evidence of the P1 issues has been reproduced here. Valid
scheduler metadata must keep live requests' cache slots disjoint, as in
the upstream contract. The new kernel does not repair allocator violations.

## Performance decision

The direct packed MXFP4 kernel has no BF16 tensor-core MMA path and can
read/decode weights repeatedly when multiple verification tokens select the
same expert. It must not replace Marlin automatically. A lower-risk option,
`--marlin-situ-qdq` / `spec4-marlin-qdq`, keeps both Marlin GEMMs and fuses
SiTU with per-32 MXFP8 QDQ. It is useful only when the model actually
uses QDQ emulation and the activation meets the eligibility guards.
The GPU harness now includes isolated epilogue parity/timing. This option
is also opt-in; do not infer a model speedup from fewer launches.

## Verification and use

```bash
git switch optimization/sm80-fused-moe-kda
git pull --ff-only
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-reviewed-dual
bash scripts/build_sm80.sh ./vllm-reviewed-dual kimi-k31-sm80:reviewed-dual
```

In the patched GPU environment:
```bash
python tests/gpu_sm80_dual_fusion.py --quick
# Set K,N,E,TOPK from the actual local packed model; TP uses actual local E.
python tests/gpu_sm80_dual_fusion.py --shapes "${K}x${N}" --rows 1 4 5 6 8 \
 --experts "$E" --topk "$TOPK" --moe-mode tp --heads 6 --widths 5 \
 --out reports/dual-fusion-reviewed.json
python scripts/select_dual_fusion.py reports/dual-fusion-reviewed.json \
 --moe-shape "${K}x${N}" --rows 1 4 5 6 8 --experts "$E" --topk "$TOPK" \
 --moe-mode tp --heads 6 --width 5 --plan-out reports/fusion-plan.json
```
For TP8 use heads 12. For EP use the actual rank-local E and
`--moe-mode ep --global-experts GLOBAL_E` in both commands. The EP test
simulates local and remote routes, not inter-rank communication.
Default quick tests are synthetic and are not a production selection.
The plan only enables shapes and routing tested for that GPU and source
fingerprint. Share the same plan with every rank; if any runtime differs,
regenerate. Use the output launcher_args with the **previous spec4-fused**
profile and no other direct-fusion flags except those emitted. Explicit
experimental fusion profiles intentionally permit unmeasured settings.
An empty launcher_args means no eligible measured winners. No need to
force a direct MoE path if Marlin is faster.

Compare the previous graph/spec4-fused, spec4-marlin-qdq, KDA-only, MoE-only,
and both (only if passing), holding PP transport NCCL, layout, context,
dtype and target weights constant. Re-run C1 4K/512 output and real coding
tasks, include acceptance and p95 TPOT, and compare against 109.36 ms.
Test eager/graph parity, cancellation, cache reuse, long context and
compute-sanitizer isolated kernels. Preserve current production branch.

## Verification limits

This is a source review, not a compiled or hardware-certified release.
The author environment has no A100 or installed Triton and cannot directly
clone the repository. Host check and GPU test execution are not certified
unless explicitly evidenced. No measured new token/s or guaranteed target.
