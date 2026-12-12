# Direct E4M3FN to BF16 codec qualification

Status: EXISTING_CANDIDATE / CPU_AST_PASS / CUDA_UNQUALIFIED / DEFAULT_OFF.

The integrated branch already has `--mqa-direct-bf16` and a separate
`--prefill-direct-bf16` candidate. Both score kernels decode raw bytes
inside the Triton matmul kernel. There is no intermediate global FP32
tensor to eliminate here. Do not introduce a duplicate direct conversion
or a new rounding rule. The existing direct decoder is unchanged.
Paged direct dispatch now checks SM80 and E4M3FN query dtype, as the
prefill wrapper already does. Off behavior and stock score math unchanged.

CPU: executed the actual direct decoder function AST extracted verbatim
from base 384af31b2ae3256cb507f5a031cef73ef13884fb in a scalar bitcast
model, compared all 254 finite encodings to independent exact values;
both NaN encodings checked against explicit direct construction. Two
unittest groups passed; CPU test blob d02e3377d8c2103d9c888062ae6ff84009beb147.
The second group models all 256 E8M0 codes; the pinned Marlin conversion
intentionally maps code 0 to zero despite the specification's 2^-127.
BF16 can represent that value (0x0040). The prior caveat records existing
behavior, not a new regression. No change to scale conversion. No actual
checkpoint scanned and no native-runtime equivalence claimed.

The CPU codec result does not establish CUDA NaN payload, instruction
generation, bitwise logits, ordered top-k or latency. New GPU test
compares every byte including NaNs against actual compiled reference,
then prefill and unpaired paged FP32 scores and graph replay, invalid
pages/requests, local offsets and poison tails. If CUDA NaN encodings
differ, strict gate fails; do not relax without explicit review. No
model or GPU accessible here; GPU script not run.

After fresh build and all-off comparison against venv5:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_mqa_direct_codec.py --widths 257 4096 32768
```
Test actual head geometry and 1M where capacity permits. Then qualify
`--mqa-direct-bf16` alone against identical serving configuration, not
paired MQA or sharded prefill. Require matched score bits, ordered
top-k and model logits, no quality change or latency/capacity regression.
The prior row-shard stock A/A ordering failure remains unresolved.
