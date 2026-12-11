# SM80 Marlin final dead register lookahead elision

Status: SOURCE_IMPLEMENTED / HOST_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.

Base 38dd3a18846b623f074d12add3483abb866d4eb9.

## Why this target

The three routed BF16/MXFP4 E8M0 M8 geometries have two register
subtiles per K tile and a four-stage shared pipeline. The last odd
subtile consumes buffer 1. Stock also loads the next K tile's
buffer 0 immediately before that odd matmul, even at slice_iters=1.
At a slice boundary there is no next consumer; start_pipes() loads
buffer 0 again before the next slice's first matmul. Grouped scale
and no-ZP specializations do not use the dead scale in the epilogue.

The candidate skips only that final shared-to-register lookahead:
A ldmatrix, B quantized fragment and scale fragment. It does not
skip any global cp.async, commit group, wait group, CTA barrier, MMA,
FP4 dequantization, scale multiplication, FP32 accumulation,
Split-K reduction or output store. The selector, geometry and grid
remain unchanged. All-off and the other independent specializations
compile with the guard constant true. A new runtime branch per tile
can offset the saved instructions; no latency claim.

For a slice of L K tiles, stock executes 2L+1 modeled register
fetch bundles; candidate executes 2L. Each bundle contains the
same A/B register reads, though scale behavior differs by subtile.
One bundle removed: 33.33% at L=1, 20% at L=2, 11.11% at L=4,
3.03% at L=16. This is not percent of all kernel instructions or time.
Illustrative schedule sweep (not actual Kimi local dimensions):
48 configurations each, parallel blocks 16/32/80/128, grids
108/216/324/432, all three geometries. Modeled avoided bundle
fractions: K=7168 N=512: 0.537-5.969%; K=256 N=7168:
11.111-22.675%; K=512 N=256: 7.648-33.333%;
K=1536 N=256: 2.686-33.333%. W2-like short K warrants testing.

## Weight layout audit and rejected changes

The pinned upstream marlin.cuh blob af4d4730ba3a7cc2e64460f596f7e9f48de3408f
already uses unpredicated 16B cp.async.cg.shared.global for B. The
unrolled address formula maps each consumed B fragment exactly once
to the original packed global row and column. Modeled 8-lane 128B
vector-load segments cover all 32 four-byte shared-memory banks
exactly once. Do not add a B swizzle or replace the cache modifier
without device evidence; this is a geometric analysis, not SASS
or hardware bank-conflict measurement. No HBM byte saving claimed.

## Host evidence

Executed Python tests/test_sm80_marlin_tail_load.py (Git blob
9bfb35922651dcd537b0fe9bcf96d5677d09546b) locally: 3/3 passed.
1,285 symbolic register-lifetime cases (slice lengths 1..257,
five start rows), 720 DP/SK partition cases, 189 B address/layout
cases. The model does not execute compiled CUDA or model weights.
Independent candidate instantiations and generator/launcher tests
updated; full generator and full integration test results require
separate execution.

## Existing scale parity caveat

The pinned upstream dequant.h blob 825a5710379697e8bd18271593f237b58238fd7a
documents that E8M0 byte 0 (2^-127) expands to zero in stock BF16
scale conversion. Its bit construction also maps byte 255 to
BF16 exponent 255, mantissa 0. Neither the earlier scale-reuse
candidate nor this candidate changes those stock semantics.
Native-vs-Marlin equivalence cannot be inferred from stock
bitwise A/B alone; inspect real scale codes and native handling
before claiming official-runtime parity. No checkpoint was read here.

## Qualification

Default-off --marlin-tail-load. Only independently selected M8
BF16/MXFP4 geometries, same existing resource gate. No combination
with metadata or scale reuse; require mode rejects fallback.
Use fresh build, keep venv5 unchanged. Match integrated all-off to
venv5 first. Then:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_marlin_meta_warp.py --candidate tail-load --shapes 128x128 256x128 512x256 1536x256 --rows 1 5 8
```
Include actual local dimensions and expert count. Verify same bits
at W13, SiTU-QDQ, W2 and MoE, eager and graph replay, reset locks,
sanitizer, resource/occupancy gate, compiled SASS and W13/W2 timing.
No adoption without real paired model parity/performance at 4K,
32K and 1M; the condition and extra host getenv also need A/B.
