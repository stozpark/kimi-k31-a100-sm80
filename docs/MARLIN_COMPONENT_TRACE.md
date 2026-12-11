# Marlin component trace (SM80)

Diagnostic-only, default off. Trace ranges bracket the actual input-QDQ,
route alignment, W13, activation (including existing SiTU-QDQ), W2 and
final expert reduction calls. Neither GEMM's operands, precision, FP32
reduction, router weights, activation expression nor ordering changes.
There are no new CUDA operations except NVTX push/pop when enabled.
Off uses a shared nullcontext; there is still host interpreter overhead.
Measure production speed separately without traces. No speedup is claimed.

The trace labels are SM80_MARLIN/input_qdq, align, w13, activation_qdq,
w2, reduce. They cover the regular routed Marlin path, not routing logits
or expert selection before Marlin, shared experts, TP collectives or
the full MoE layer. These ranges are CPU enqueue scopes, not GPU event
durations. Use CUDA launch correlation in Nsight Systems, sum only
nonoverlapping critical-path intervals, inspect every TP lane and PP
stage; do not sum CPU scope durations as GPU time.

Use the existing successful command and append
`--graph eager --marlin-trace --nsys-output /path/to/fresh-label --nsys-delay 8 --nsys-steps 20`
to **scripts/launch.py**, with the Spec4 Marlin-QDQ profile flags explicitly
specified. target_profiles.py appends its decode graph option last, so
do NOT use it to override --graph with eager. Run separate representative
short and long requests. Profile the stock configuration only. Keep
the existing venv5 image; use a new build/environment. For real graph
replay use ordinary uninstrumented Nsight kernel trace and separate
wall-clock timing; eager NVTX does not describe graph replay latency.

Host: `python -m unittest discover -s tests -p test_sm80_marlin_trace.py -v`.
Scope insertion was mechanically checked by removing only the added
wrappers/import and recovering the exact previous source. Full CUDA
build, CPU suite and real model profile still require execution.

Original-runtime contract: preserve the Kimi model equations, original
MXFP4 checkpoint, routing/top-k domain and KDA FP32 state. Existing
BF16 latent KV is allowed as a precision difference from the supported
GPU default FP8 cache; do not add further quantization or approximate
operators. Exact native MXFP8 scale and GEMM numerical equivalence is
not established by this trace. No promotion based on diagnostics.

CPU evidence (this development session): 164/164 source-matched policy and
NVTX scope contract cases passed in local Python using mock NVTX. Exact
Git blobs: trace helper d10915b9097bda117f4c303cf205efa634ee3dd0;
launcher policy 99dc7a12f154075e3591c7928dd8cafa6c146f86. The sweep
checked accepted/rejected settings, TP/PP guards, disabled-policy
noninterference, exception-safe balanced scopes and env flag reset.
This was a standalone test of those two exact blobs, not execution of
full launch.py or GPU NVTX, full host suite, CUDA build or inference.
