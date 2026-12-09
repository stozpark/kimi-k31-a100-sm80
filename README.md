# Kimi K3.1 Pro / A100 SM80 / CUDA 13

## Marlin-QDQ 50 tok/s campaign

The user-reported 3-node control reached 33.41 tok/s (4K), 32.86 (32K). See [MARLIN_QDQ_50.md](docs/MARLIN_QDQ_50.md) for the opt-in low-M QDQ, direct E4M3 rounding, active-route alignment, Markov tuning, matched profiles and strict qualification. This branch has no new GPU measurements.

## Three-node C1 30 tok/s campaign

See [C1_30.md](docs/C1_30.md) for the 24-GPU integrated candidate, local TP8 all-reduce tuning, paired DSA, vocab-local greedy drafting, draft W8A16, position-level metrics and matched qualification steps. All new speed paths are opt-in; no new GPU measurements are claimed.

## Tensor Core MXFP4 MoE candidate

See [MMA_MOE.md](docs/MMA_MOE.md) for grouped low-M BF16 MMA, split-K tuning, PTX/parity qualification, matched hot/cold timings and the remaining 50 tok/s work. This branch inherits the static PP experiment; both optimizations remain opt-in. No GPU speedup is claimed.

## Static PP transport candidate

See [STATIC_PP.md](docs/STATIC_PP.md) for opt-in metadata-free NCCL PP,
synthetic distributed parity tests and same-image C1 comparisons. Default
transport stays stock NCCL; no measured static PP speedup or GPU certification.

## Target decode candidate
See [FINAL_TARGET.md](docs/FINAL_TARGET.md) for the integrated fast branch, build commands, launch profiles and real acceptance benchmark. This branch is experimental and has no measured 50/100 tok/s result yet.

**Experimental source-pinned SM80 port with build, kernel checks and latency tuning. Not GPU-certified.**

Target: moonshotai/Kimi-K3.1-Pro, original compressed MXFP4 weights, 3 or 4 nodes of 8 A100 80GB GPUs, CUDA 13.x only. Text-first for coding agents. Primary metric: single-request decode tok/s, with quality and long-context parity gates. 50 and 100 tok/s are engineering targets, not predictions.

## Sources (2026-12-06)
- [Official model](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) and [config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json).
- [Official vLLM recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro) and [day-0 implementation overview](https://vllm.ai/blog/2026-11-04-kimi-k31-pro): 93 layers, 69 KDA + 24 sparse MLA, 896 routed experts, 16 active, 1M context; MXFP4 routed weights, other weights BF16. The recipe specifies vLLM 0.35.0+nightly and does not list A100.
- [DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark): verify the draft configuration and PP support from the pinned source; do not assume arbitrary TP works.
- [DeepSeek V4.1 SM80 attention](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/attention/) and [indexer](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer/) are references only. Packed KV layouts and attention semantics differ.

## Build the patched CUDA 13 image
From the project root on a Docker build host:
~~~bash
bash scripts/prepare_upstream.sh /path/to/vllm-src
bash scripts/build_sm80.sh /path/to/vllm-src kimi-k31-sm80:cu13
~~~
The first command downloads the exact pinned vLLM source and checks base blob
hashes before writing the overlay. The second builds the upstream Dockerfile
(CUDA 13.2.1 default, SM80 target) and verifies the installed overlay bytes.
The official unpatched image is **not** the serving image. `resolve_image.sh`
is for comparing an official image only. Distribute the same local image via
docker save/load or push to an authorized registry and pin the registry digest.
For Apptainer/Singularity, use an identical SIF hash on each node. Check the
driver against the actual CUDA image; no CUDA 12.9 fallback. No successful
Docker build has been demonstrated in this authoring environment.

## Physical A100 checks
Mount this repository at the same path inside the patched image and run:
~~~bash
python scripts/verify_runtime.py --gpu
python tests/gpu_sm80.py --out reports/kernel-sweep.json
~~~
This checks Kimi FP8 index Q/K quantization, strided 64-token packed pages,
paged/non-paged MQA, invalid page masking, top-k selection and sparse MLA.
It sweeps context 4K/32K/128K, 1/4/8 rows, and 6/12 MLA heads. The results
are synthetic kernel latencies, not model TPOT. In the patched upstream
checkout with test dependencies installed, the vendored #68633 regressions
can additionally be run with:
~~~bash
python -m pytest tests/v1/attention/test_triton_mla_sparse.py -k "not fused_q"
~~~
The DeepSeek-V3.2-only fused Q tests are excluded because that separate
model-specific patch is deliberately not in this overlay. Run these tests
before attempting full model serving; any failure blocks qualification.

## Checkpoint

Review model license and remote code. Pin model and draft revisions with HfApi().model_info(repo).sha, then use hf download --revision. No automatic checkpoint download. Allow ~1.56 TB weight storage plus loader/repacking headroom. Run the following inside the selected runtime on each node, with GPUs and private network available:
~~~bash
python scripts/preflight.py --model "$MODEL" --nodes 3 --out reports/node0.json
python scripts/audit_source.py --out reports/source-node0.json
~~~
Compare all config/index/source hashes and runtime versions. Reports contain potentially private paths and network details; never publish them unredacted. A shard-size check is not a checksum. Review the exact CLI and model dispatch before attempting serve.

## Network
Run on each node with distinct RANK and matching NODES/HEAD/IFACE:
~~~bash
export NCCL_SOCKET_IFNAME="$IFACE" GLOO_SOCKET_IFNAME="$IFACE" NCCL_DEBUG=INFO
torchrun --nnodes "$NODES" --nproc-per-node 8 --node-rank "$RANK" --master-addr "$HEAD" --master-port 29499 scripts/nccl_probe.py --out "reports/nccl-${NODES}n.json"
~~~
Measure 1,2,3,4 nodes; use private cluster interface and unique rendezvous ports. Inspect NCCL logs for transport/GDR; no unconditional privileged mode or hardcoded HCA.

## Bring-up and tuning
| Layout | Purpose |
|---|---|
| 3n-tp8-pp3 | 24 GPU baseline |
| 4n-tp8-pp4 | 32 GPU memory/control baseline |
| 4n-tp16-pp2 | primary latency challenger |
| 3n-tp24-pp1 | experimental, non-spec only |
| 4n-tp32-pp1 | experimental, non-spec only |

Start eager, no spec, no prefix caching, explicit BF16 latent KV and Triton sparse MLA:
~~~bash
python scripts/launch.py --layout 3n-tp8-pp3 --rank "$RANK" --head "$HEAD" --iface "$IFACE" --model "$MODEL" --text-only
# Add --run after exact-source and kernel review.
~~~
Run on every participating node with same args except rank. No automatic remote execution. Use your scheduler. API defaults to loopback. Non-loopback requires VLLM_API_KEY and a private firewall. Never expose distributed control ports. Review trust-remote-code. No offloading or global architecture-guard bypass.

Marlin is an explicit candidate default: validate MXFP4/SiTU and activation QDQ. Compare --moe auto if necessary; do not silently change precision. After eager parity, compare --graph decode, --mqa-ctas-per-sm 2|4|6|8|12|16, --mla-splits 0|1|2|4|8|16|32, --ep, --prefix, and --spec 3|4|5|7 --draft "$DRAFT" --experimental-spec-pp. TP24/32 explicitly gated and excluded from speculative candidates. See docs/PORTING.md.

## Benchmark
~~~bash
python scripts/bench.py --model "$MODEL" --label tp8pp3-eager-s0 --contexts 4096 32768 --concurrency 1 4 8 --output 512
python scripts/rank.py --context 4096 --output 512
~~~
Use unique labels for image/source/model revision and flags; benchmark after warmup. Report median/p95 TPOT, TTFT, aggregate throughput separately. 128K input needs server context larger than input+output. Synthetic random prompts are not a substitute for real coding workload, especially draft acceptance. Compare cold and warm prefix separately; qualify by quality before speed.

## Host tests
~~~bash
python -m unittest discover -s tests -v
python -m compileall -q scripts tests overlay
for f in scripts/*.sh; do bash -n "$f"; done
~~~
No physical A100 or target checkpoint is accessible to the authoring environment. The experimental kernel overlay and build/test scripts exist; CUDA kernel compilation, complete checkpoint loading, full-model parity and measured throughput remain unverified.

## Quality-critical native core candidates

See [QUALITY_CORE_50.md](docs/QUALITY_CORE_50.md) for the three isolated research prototypes, strict GPU gates, and sequential reference/candidate model-quality comparison on a single 24-GPU cluster. None is production-qualified.
