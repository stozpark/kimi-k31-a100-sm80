# SM80 Marlin expanded E8M0 scale reuse

Status: SOURCE_IMPLEMENTED / HOST_DATAFLOW_MODEL_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.

## Scope and equivalence

The three M8 BF16/MXFP4/E8M0 group-size-32 geometries have
b_sh_wr_iters=2 and group_blocks=2 < thread_k_blocks. Stock fetches
eight raw scale bytes at k=0 and copies those bytes to buffer 1 at k=1.
Each matmul then expands the same eight bytes using two calls to the
same dequant_fp8_scales helper. The candidate expands once immediately
after the even register load and copies the complete 16-byte expanded
buffer into buffer 1 before matmul(0). The next tile's prefetch can
overwrite buffer 0 before matmul(1); buffer 1 remains independent.
Each consumption sees the same scale bits as stock, assuming the
helper's deterministic value semantics. The final unused lookahead is
still fetched; it may also be expanded and is never consumed.
No scale multiplication, rounding operation, FP4 dequantization,
MMA instruction, accumulator, Split-K partition, reduction order,
global memory traffic or async wait/barrier was changed in source.
The transformation eliminates one of two scale expansions per consumed
tile pair but copies 16 rather than 8 register bytes. This is not a
claim about instruction count, compiled scheduling or achieved speed.

## Isolation and evidence

Three extra independent MoE instantiations; no combination with warp
metadata, no stock selector or dense generation change. Stock tile and
grid selected first. The existing strict register/local/shared memory
and active CTA occupancy checks apply to this candidate too. Default
off, direct C++ mode conflict rejected, require mode rejects fallback.

An independent JS host dataflow model executed 1320 geometry/slice/
warp/lane/seed cases, 25200 consumed subtile comparisons, with
25200 stock and 12600 candidate modeled consumed
expansions. This is not CUDA conversion or compiled-code testing.
Added Python lifetime and geometry contracts and updated the real
generator test and launch isolation suite. The Python suite, actual
generator, CUDA build and GPU tests were not executed in this session.
No performance claim and no deployment approval.

## Qualification

Build a fresh image from the pinned upstream; keep venv5 unchanged.
First match integrated all-off against venv5. Then independently run:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_marlin_meta_warp.py --candidate scale-reuse --shapes 512x256 1536x256 --rows 1 5 8
```
Use actual local expert dimensions and counts. The GPU gate requires
W13, SiTU-QDQ, W2 and MoE bitwise equality in eager and graph replay,
finite results and reset locks; any fallback fails require mode.
Run sanitizer, inspect compiled instructions and register use, profile
W13/W2 separately, then append --marlin-scale-reuse alone to the
matched Spec4 Marlin-QDQ baseline and measure repeated paired TTFT,
TPOT, acceptance, memory fit and output/logprob parity at 4K/32K/1M.
Do not deploy on missing parity, resource gate rejection, or regression.
Official Kimi/native MXFP8 vs Marlin QDQ parity is still a separate audit.
