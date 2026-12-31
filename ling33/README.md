# Ling 3.3 Flash on two 8 × A100 80 GB nodes

[한국어 구동 및 성능 검증 매뉴얼](RUNBOOK_KO.md)

Experimental, CPU checked. This directory lives alongside the independent Kimi
CUDA engine. The Kimi binary cannot load Ling's hybrid KDA/CSA architecture.
Use the upstream vLLM model implementation, its FP8 W8A16 Marlin path and Ray.
The existing Kimi launch options and checkpoints do not apply.

## Reproduce the merge

Run from this directory with Git identity configured. Use a new destination.
The initial fetch requires GitHub access. The script makes six local commits.
It verifies the resulting merge tree against the resolved patch before committing.

```bash
bash prepare.sh /work/vllm-ling33
python check.py /work/vllm-ling33
TRITON_INTERPRET=1 python check.py /work/vllm-ling33 --interpret
```

* vLLM main e48a6315fb225a65fdf0c48f84c0754207944c97 includes #77379.
* vLLM #68633 f73692fde9bb864f73e839f28f4ffad90a561a02 by the upstream contributors.
  68633.patch carries their changes under the original Apache-2.0 terms.
  The four conflict regions in deepseek_v32/common/kernels.py retain main's
  MXFP4 layout and scale arguments and pass byte views to the FP8 path on SM80.
* ling.patch adds E4M3 byte I/O to the Ling CSA codec and paged QK scoring.
  It leaves fused selection and DeepGEMM prefill gated. SM80 uses FP16 for
  exactly representable decoded E4M3 operands and FP32 accumulation.
  Activations and the MLA cache remain BF16. DCP and PCP stay at one.

If PR refs become inaccessible, apply 68633.patch, ling.patch, guards.patch, csa_sm80.patch, decode.patch and low_m.patch in that order with git apply
in a fresh checkout at the listed main SHA. This reproduces the file contents.
Never apply these patches to the Kimi source tree.

## Build and qualify

Use a dedicated environment and the same CUDA toolkit, PyTorch, Triton, vLLM
source and Ray version on both nodes. Build on both or distribute one matching
wheel. Use a trusted local checkpoint and the same absolute model path.
The launcher enables remote model code. Keep the endpoint on a private network.
Export LING_PORT in both terminals if Kimi is already running on 8200.

```bash
export TORCH_CUDA_ARCH_LIST=8.0
uv pip install --torch-backend=auto -e /work/vllm-ling33 'ray[default]' pytest
python gpu_check.py
(cd /work/vllm-ling33 && python -m pytest -q tests/models/bailing_v3/test_csa.py \
  tests/v1/attention/test_triton_mla_sparse.py tests/v1/attention/test_sparse_mla_kv_cache_layout.py)
```

With an existing trusted Ray cluster, check that ray status shows 16 free GPUs
on the two nodes. Set VLLM_HOST_IP to each node's own routable IP and
VLLM_USE_DEEP_GEMM=0 before starting workers. For a fresh cluster run
ray start --head --node-ip-address="$VLLM_HOST_IP" --port=6379 on the head
and ray start --address="$HEAD_IP:6379" --node-ip-address="$VLLM_HOST_IP"
on the worker. Start the following on the head only.

```bash
bash serve.sh /models/Ling-3.3-flash --load-format dummy
# Stop that test process before starting the real server.
bash serve.sh /models/Ling-3.3-flash
# In another terminal with real weights
python smoke.py
```

Verify TP8 stays inside each node, PP2 spans nodes and routed experts use EP
and Marlin. Check for TRITON_MLA_SPARSE on sparse layers and Triton KDA.
Leave global attention backend selection automatic. Inspect per-rank memory.
Smoke checks token counts and continued generation across the CSA boundary.
Compare generated IDs and logits against a known-good Ling deployment before
production use. Vision, graph capture, DSpark, prefix caching and long context
require separate tests.

## CPU evidence

See cpu.log for isolated tests using Python 3.12, torch 2.16.0+cpu, Triton 3.9.0
and pytest 9.2.0. check.py reads actual function definitions via AST to avoid
loading CUDA extensions. BF16 MLA is cross-compiled. Numerical MLA uses FP16
because the Triton CPU interpreter treats BF16 dot inputs as raw uint16.
The interpreter warns on an intermediate negative infinity subtraction for
fully masked rows. The test checks those outputs are zero.
The GitHub connector supplied the changed files and diff. A local three-way
merge on that file subset and a replay with substitute local refs gave identical
files. The full network fetch, vLLM installation, GPU tests, FP8 weight loading,
distributed execution and real generation have yet to run.

## CPU qualification before allocating GPUs

Run these commands from ling33 on Linux using the checkout produced above.
Use the same Python environment as check.py. Keep assertions enabled.

```bash
python audit.py /work/vllm-ling33
python kda_cpu.py /work/vllm-ling33
TRITON_INTERPRET=1 python kda_cpu.py /work/vllm-ling33
python distributed_cpu.py /work/vllm-ling33 --shared
python test_checkpoint.py
python checkpoint.py /models/Ling-3.3-flash
```

The last command reads config.json and local safetensors headers only. It
expects separate gate/up/down and weight_scale_inv tensors for 68 × 512
routed experts. A mismatch can indicate a different checkpoint schema.
Header checks cannot detect incorrect tensor values or validate CUDA repacking.
The local snapshot was unavailable during development.

The launcher uses VLLM_PP_LAYER_PARTITION=38,34 and explicitly selects Triton
for both KDA paths. Export the same partition on both nodes before starting
Ray workers. To compare the equal-layer control, set 36,36 on both nodes and
the launcher. Check the effective split in the worker logs.

| Split | Routed layers | KDA layers | CSA layers | Routed FP8 GiB per rank |
| --- | --- | --- | --- | --- |
| 36,36 | 32 / 36 | 32 / 31 | 4 / 5 | 30 / 33.75 |
| 38,34 | 34 / 34 | 34 / 29 | 4 / 5 | 31.875 / 31.875 |

These counts exclude scales, shared experts, dense layers, vision and runtime
memory. Benchmark both splits before deciding which to deploy. Keep automatic
MLA selection so KDA and CSA can use their respective backends.

See audit.log for results. The tests extract pinned upstream definitions with
AST or source slicing. They use synthetic weights and selected functions in
isolation. Marlin validates input bytes up to the CUDA repack boundary and
inverts the scale permutation. The KDA interpreter uses module-qualified FLA
math aliases and FP32 output to isolate recurrent state math. SM80 compilation
uses BF16 output. The cache test covers slot mapping and strided MLA views.
It does not allocate a full vLLM hybrid cache or test the scheduler.

The 16-process test executes the model's PP forward with synthetic layers
and shared-memory collectives. Remove --shared for a separate local Gloo test.
Gloo socket creation was denied in the development environment. Neither mode
qualifies Ray placement, NCCL, model quality or GPU memory capacity.

## SM80 launch profiles and regression checks

For a clean source tree prepare.sh applies guards.patch after ling.patch.
For an existing checkout made by the prior prepare.sh at the pinned revision,
run the following from ling33 with the working tree clean on each installation.

```bash
src=/work/vllm-ling33
git -C "$src" apply --check "$PWD/guards.patch"
git -C "$src" apply "$PWD/guards.patch"
```

The patch exposes fused MLA projections to FP8 skip selection before loading
(vLLM PR 72434) and masks invalid request, mapped row and workspace indices
in the shared remap kernel (issue 76364). Keep this checkout dedicated to Ling.
Use the patched source for each command below.

```bash
python policy_cpu.py "$src"
python remap_cpu.py "$src"
TRITON_INTERPRET=1 python remap_cpu.py "$src"
python test_serve.py
```

Policy tests isolate upstream functions with mocked CUDA capabilities. The
custom all-reduce predicate uses a synthetic 8 MiB threshold. No NCCL or
Marlin GEMM performance is inferred. The remap harness directly runs the
Triton kernel and cross-compiles four specializations. The launch tests
use a mock executable. See guards.log.

| LING_PROFILE | Max length | Tokens per scheduler iteration | Prefix cache |
|---|---:|---:|---|
| smoke (default) | 8192 | 2048 | off |
| reuse | 32768 | 8192 | on |

Both profiles request Marlin for FP8 linear and expert operations, eager mode,
chunked prefill and one active request. The custom all-reduce is disabled
by default. LING_CUSTOM_AR=1 permits topology-based selection. Vary one
setting at a time with LING_MAX_LEN, LING_BATCHED_TOKENS and LING_PREFIX=0/1.
A larger token budget can reduce prefill iterations but increases temporary
storage. For 2176 int32 indices per scheduled token, the logical top-k buffer
alone grows from 17 MiB at 2048 to 136 MiB at 16384.

On a dedicated server, use real weights and restart between the two launches.
Run the corresponding probe in a second shell after each startup. Use a fresh
baseline filename. Both runs must use the same port and environment.

```bash
LING_PROFILE=reuse LING_PREFIX=0 bash serve.sh /models/Ling-3.3-flash
python prefix_probe.py record /tmp/ling-baseline.json

LING_PROFILE=reuse LING_PREFIX=1 bash serve.sh /models/Ling-3.3-flash
python prefix_probe.py compare /tmp/ling-baseline.json
```

The probe requires a positive prefix hit counter delta on the second suffix
and checks 32 greedy IDs per request. Concurrent traffic can skew counters.
Investigate any mismatch with cache-off repeats before attributing it to APC.
CPU checks cover CSA chunk arithmetic and aligned prefix offsets. Actual KDA
checkpoint restoration, GPU memory, throughput and hits require a live server.

## Optional SM80 Ling prefill

Follow [section 10](RUNBOOK_KO.md#10-sm80-csa-prefill) for existing checkouts,
shadow qualification and A/B runs. The default is off. Apply csa_sm80.patch
after guards.patch on both nodes. Do not enable the new path on an old build.

## Opt-in C1 decode experiments

See [the Korean runbook, section 12](RUNBOOK_KO.md#12-c1-decode) and
[CPU evidence](decode.log). Apply decode.patch after csa_sm80.patch.
Use LING_GRAPH=eager|decode, LING_CUSTOM_AR=0|1|tp8 and
LING_CSA_DECODE=off|shadow|on. Defaults remain eager, 0, off.
Graph replay and TP8 collectives need separate real hardware qualification.

## Low-batch KDA and FP8 Marlin experiments

See [section 13](RUNBOOK_KO.md#13-kda--marlin) and [CPU results](low_m.log).
Apply low_m.patch after decode.patch. Defaults LING_KDA_BV=32 and
LING_MARLIN_ALIGN=off retain stock math and routing. The EP8 experiment
changes route alignment only. It does not introduce MXFP8 activation QDQ.

FP8 Marlin 반복 출력 조사와 선택적 #64949 A/B 절차는 [운영 매뉴얼 14절](RUNBOOK_KO.md)을 참고한다. 기본 빌드는 유지된다.
