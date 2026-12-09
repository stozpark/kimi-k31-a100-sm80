# Experimental SM80 Tensor Core MXFP4 MoE

## Scope

Based on `optimization/static-pp-sm80`; existing Marlin/vector fusion,
KDA, DSpark and PP profiles remain selectable. The reported 3-node C1
spec4 dual-fusion baseline is 12.48 tok/s (4K), 12.29 tok/s (32K).
No speedup from this branch has been measured. The inherited PP graph
path also still needs distributed GPU qualification.

SM80 has no native floating-point FP4 MMA. This is weight-only MXFP4:
read the existing Marlin E2M1/E8M0 layout, decode tiles to BF16, use
BF16 `tl.dot` with FP32 accumulation. No full-model BF16 weight copy.
The original vector path continues to use the same weight decoder
followed by conversion to FP32. The candidate is not native W4A4.

- W13: group local expert routes in 16-row MMA tiles and reuse weight
  loads for multiple verification tokens. M=1 avoids the grouping launch;
  unused rows are masked. Duplicate routes and EP nonlocal routes handled.
- Balanced split-K exposes CTAs at low M; FP32 partials are reduced
  before the original BF16 rounding, SiTU and optional MXFP8 QDQ.
- W2: MMA and FP32 partial reduction; for split-W2=1, fuse BF16
  router multiply and write BF16 rather than FP32 route results.
- Final reduction uses fixed route order. No atomics on output data.
- M=1..8, topk<=32, aligned K/N, SM80 BF16, packed Marlin weights,
  bias-free SiTU, supported expert map. Unsupported shapes, hooks,
  LoRA and batch-invariant mode fall back to stock Marlin.
- No runtime fallback on compile/launch error after selection.
  The extra per-call scratch allocation is capped at 64 MiB; this is
  not a cap on the complete model CUDA graph pool. Re-profile memory.

Low-M decode remains memory-bound. A 16-row tile may have one or a few
useful rows; when experts differ, grouping cannot manufacture reuse.
Dequantization, layout conversion, register pressure and split-K
traffic may make this slower than Marlin or the vector fusion. A
measured winner must beat both. The implementation is a candidate,
not a claim of optimal SASS or achieved 50 tok/s.

## Build and test

```bash
git fetch origin
git switch optimization/tensorcore-moe-sm80
git pull --ff-only
python scripts/host_check.py
bash scripts/prepare_upstream.sh ./vllm-mma-sm80
bash scripts/build_sm80.sh ./vllm-mma-sm80 kimi-k31-sm80:mma
```

Distribute identical patched runtime to every node; keep previous
working image. Run `scripts/verify_runtime.py --gpu` on each node.

Run within patched A100 runtime, dedicated GPU, before serving:
```bash
python tests/gpu_sm80_mma.py --quick --out reports/mma-quick.json
python tests/gpu_sm80_mma.py --shapes "$K"x"$N" \
  --experts "$LOCAL_EXPERTS" --topk "$TOPK" --mode tp \
  --rows 1 4 5 6 8 --out reports/mma-tp-real-shapes.json
python scripts/select_mma.py reports/mma-tp-real-shapes.json
```

Use actual local expert dimensions, count and routing policy, not example
values. Test TP and EP separately when used. The test requires actual
BF16 mma.sync PTX for both GEMMs, agreement with stock Marlin and an
independent unpack/reference path, and graph replay with changing
activations/IDs, duplicate routes, and all-nonlocal EP routes. Timings
compare the new MMA candidate with stock and original vector fusion,
with hot and rotating >=96 MiB selected packed-weight sets. The
"disjoint" pattern offsets routes by topk modulo expert count; if
the number of routes exceeds E it wraps. The report includes actual
unique active experts and valid route counts. Component timings are
not end-to-end throughput. The selector requires every declared case
and a gain against both baselines in hot/cold regimes. A null winner
means there is no globally qualified configuration for that sweep.

The default tuning (32,64,2,2,4) is an unmeasured hypothesis. The
no-split (32,64,1,1,4) configuration is also important, especially
for memory-bound C1. Sweep split-K, BN, BK, warps based on real shapes.
`--fusion-plan` still controls inherited KDA/other paths; it does
not select MMA tuning. Pass explicit measured MMA flags.

## Full model ablations

Keep 3-node C1, memory, context, graph and every other flag fixed.
Use the same actual target and draft checkpoints and image. Keep
`--pp-static off` initially to isolate MoE.

1. `spec4-dual-fusion` (existing vector MoE + KDA).
2. `spec4-fused-kda` (stock Marlin + KDA).
3. `spec4-mma-moe` (new MMA + KDA).
4. Winning profile plus previously qualified PP candidate.
5. TP16 PP2 versus TP8 PP4/PP3, separately.

For example, with the existing node-specific launch args:
```bash
python scripts/target_profiles.py --profile spec4-mma-moe -- \
  --layout 3n-tp8-pp3 --rank "$RANK" --head "$HEAD" --iface "$IFACE" \
  --model "$MODEL" --draft "$DRAFT" --context "$CONTEXT" \
  --mem "$MEM" --batch-tokens "$BATCH_TOKENS" --text-only \
  --pp-static off --run
```

Add measured tuning flags if available. Do not combine --fused-moe
with --moe-mma. `graph-mma-moe` is a no-speculation profile.
`spec7-mma-moe` is a separate width experiment; it is not automatically
better. Inspect all workers' `SM80 grouped MXFP4 BF16 Tensor Core MoE
selected` logs and actual M/K/N/E/R/config to confirm selection.
Benchmark 4K/32K C1 with real acceptance counters, then longer prompts
and representative coding requests. Check model quality as well as
throughput; speculative rejection and numerical changes matter.

After distributed parity of PP graph passes independently, test:
```bash
--pp-static graph --pp-static-rows 5 --pp-fused-pack --pp-pack-sampled
```
This is an opt-in combination, not a verified winner. Spec7 requires
rows>=8. New graph pools may reduce available KV capacity.

## Remaining 50 tok/s work

50 tok/s needs 20 ms/token. The current 12.48 tok/s is 80.13 ms/token.
At 1.4 emitted tokens per cycle (only an ITL/TPOT proxy), the cycle
would need to be around 28 ms; at 3 tokens, 60 ms. Do not attribute
the entire ~113 ms ITL to NCCL. Measure MoE/KDA/DSA/draft, TP
collectives, PP transfer and CPU scheduling on a matched real trace.
The maximum contribution from making a stage infinitely fast is
limited by its measured fraction of the critical path.

Next priorities: actual DSpark counters and accepted-position profile
on coding workloads; draft LM head W8A16 and draft TP tradeoff;
spec3/4/5/7; PP graph validation; 4-node TP16 PP2 comparison;
profiling-guided Marlin/DSA/KDA/collective tuning. If memory bandwidth
dominates, additional MMA throughput alone cannot close the gap.
Do not loosen lossless rejection rules to manufacture acceptance.

## Verification status

CPU route-group and balanced split-K indexing references and tuning
selector regression: 3 tests passed locally; the two source files'
Git blob hashes were matched to the committed files. This is not
execution of the Triton kernel. Host suite, CUDA build, PTX check,
GPU parity and full-model performance are pending; this environment
cannot clone the repo (DNS blocked) and has no Triton/A100.
