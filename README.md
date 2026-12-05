# Kimi K3.1 Pro / A100 SM80 / CUDA 13

**Experimental bring-up and latency measurement harness; not a completed SM80 port.**

Target: moonshotai/Kimi-K3.1-Pro, original compressed MXFP4 weights, 3 or 4 nodes of 8 A100 80GB GPUs, CUDA 13.x only. Text-first for coding agents. Primary metric: single-request decode tok/s, with quality and long-context parity gates. 50 and 100 tok/s are engineering targets, not predictions.

## Sources (2026-12-06)
- [Official model](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) and [config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json).
- [Official vLLM recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro) and [day-0 implementation overview](https://vllm.ai/blog/2026-11-04-kimi-k31-pro): 93 layers, 69 KDA + 24 sparse MLA, 896 routed experts, 16 active, 1M context; MXFP4 routed weights, other weights BF16. The recipe specifies vLLM 0.35.0+nightly and does not list A100.
- [DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark): verify the draft configuration and PP support from the pinned source; do not assume arbitrary TP works.
- [DeepSeek V4.1 SM80 attention](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/attention/) and [indexer](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer/) are references only. Packed KV layouts and attention semantics differ.

## Runtime and checkpoint
On a dedicated Docker node:
~~~bash
IMAGE=$(bash scripts/resolve_image.sh)
printf '%s\n' "$IMAGE" > image.lock
~~~
Pull the same immutable digest on all nodes. CUDA 13-capable driver (R580+ subject to exact image requirements) is required. No CUDA 12.9 fallback. For Apptainer/Singularity, import the digest to a SIF and compare the SIF hash on every node. The CUDA version check alone does not prove SM80 kernel support.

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

Start eager, no spec, no prefix caching:
~~~bash
python scripts/launch.py --layout 3n-tp8-pp3 --rank "$RANK" --head "$HEAD" --iface "$IFACE" --model "$MODEL" --text-only
# Add --run after exact-source and kernel review.
~~~
Run on every participating node with same args except rank. No automatic remote execution. Use your scheduler. API defaults to loopback. Non-loopback requires VLLM_API_KEY and a private firewall. Never expose distributed control ports. Review trust-remote-code. No offloading or global architecture-guard bypass.

After parity, compare --moe marlin only if the exact Kimi latent MoE/SiTU format is supported, --graph decode, --ep, --prefix, and --spec 3|4|5|7 --draft "$DRAFT" --experimental-spec-pp. TP24/32 explicitly gated and excluded from speculative candidates. See docs/PORTING.md.

## Benchmark
~~~bash
python scripts/bench.py --model "$MODEL" --label tp8pp3-eager-s0 --contexts 4096 32768 --concurrency 1 4 8 --output 512
python scripts/rank.py --context 4096 --output 512
~~~
Use unique labels for image/source/model revision and flags; benchmark after warmup. Report median/p95 TPOT, TTFT, aggregate throughput separately. 128K input needs server context larger than input+output. Synthetic random prompts are not a substitute for real coding workload, especially draft acceptance. Compare cold and warm prefix separately; qualify by quality before speed.

## Host tests
~~~bash
python -m unittest discover -s tests -v
python -m compileall -q scripts tests
bash -n scripts/resolve_image.sh
~~~
No physical A100, CUDA image, or target checkpoint is accessible to the authoring environment. No production SM80 model patch, CUDA kernel build, GPU parity, or measured throughput yet.
