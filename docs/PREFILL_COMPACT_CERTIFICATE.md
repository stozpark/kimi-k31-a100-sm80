# Exact dynamic prefill certificate: compact signed statistic

Status: SOURCE_IMPLEMENTED / CPU_EXTRACTED_AST_PASS / GPU_UNQUALIFIED / DEFAULT_OFF.

Base 6118535241e453c9fbd98012e98cb43234f19639. Preserve the
original dynamic and static certificates and owner top-k/fallback.
This is not an attempt to repair the known row-shard stock A/A
ordered top-k failure.

## Proof

Let n be the valid row length, K=2048, S the selected IDs and
p the minimum selected score in the existing canonical IEEE order.
The unchanged threshold kernel rejects invalid length, wrong
cardinality, duplicate/out-of-range IDs and selected NaNs.
For bad=false, S has min(n,K) unique valid non-NaN elements.
If n<=K, S is the entire live row, so no further score scan can
change the decision. If n>K, every selected score is >=p by
construction (including equal signed zero and infinities).
Thus selected_ge=K is redundant. Reject iff a live NaN exists
or count of live scores >=p is not K. Strict cutoff tie rejection
is unchanged; no new ordering rule or approximate rank.

For each 4096-element score tile, reduce one signed contribution:
+1 for valid non-NaN score >=p, 0 otherwise, -4097 for a valid NaN.
The tile's minimum possible sum is -4097*4096=-16781312, in
int32 range; any NaN makes the sum negative. Emit -(width+1)
for any negative tile, else its count. Summing these int32
statistics after widening to int64 cannot overflow:
width<2^30, tiles<=2^18, magnitude <=2^48. One negative
tile outweighs every possible positive count in the row
(<=width). The total therefore equals K exactly iff no live
NaN exists and exactly K live scores meet the pivot.
Bad rows or n<=K skip score loads in the second pass and write
zero to every tile slot. Final rejection uses the same bad flag.

## Source cost model

The existing dynamic path launches threshold, scan, finish. This
candidate still launches three kernels. Per scan tile statistic
storage is 4 instead of 12 bytes (66.7% smaller); finish uses
one widened integer sum rather than three sums. No second
selected-ID/score gather in tile zero (up to 8192 bytes each
per valid long row). Scan reduction uses one signed sum instead
of separate ge and NaN reductions. For valid n<=K or malformed
rows the dense scan is skipped; the threshold still checks IDs.
No Q/K matmul, logits precision, fallback or collective changes.
Extra bad load/branch and int64 reduction may offset savings.
No claim of kernel latency, TTFT, throughput or memory-fit gain.

## Validation and usage

CPU source-extracted Triton-body simulation, NumPy subset:
3/3 groups passed, 3060 rows (180 long/adversarial including
1M and 2880 random/ragged), exact original dynamic flags and
independent numerical oracle; 4096 NaN count bound cases and
five width bounds. Test Git blob cb463b2b452b95cc1f24d48576ccfd0ccb449ed7.
New kernel snippet Git blob c8e50270427a62fc3e39d732b2240f291c4f4738.
This is not Triton compilation or GPU execution.
Full host integration/generator suite was not executed here.

Fresh build, compare all-off with venv5 first. Then:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_prefill_certificate.py --widths 4096 32768 262144 1048576
torchrun --nproc-per-node=8 tests/gpu_sm80_prefill_shard.py --shadow --selective --compact-certificate --ties --widths 32768 262144
```
Compare same scorer/selector, row shard, key reuse and all other
flags. Add --prefill-compact-certificate instead of
--prefill-dynamic-certificate on dense shadow-rows; require
strict stock parity including tied-set and ordered IDs before
any guarded serving. Compare warm/cold certificate/JIT,
fallback frequency, full TTFT, and 1M fit. Existing short/mid
prefill guarded-rows regression is not fixed by this proof.
