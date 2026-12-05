#!/usr/bin/env python3
"""Render a guarded multi-node vLLM command; experimental until GPU parity passes."""
import argparse
import json
import os
import pathlib
import shlex

LAYOUTS = {"3n-tp8-pp3": (3, 8, 3), "4n-tp8-pp4": (4, 8, 4),
           "4n-tp16-pp2": (4, 16, 2), "3n-tp24-pp1": (3, 24, 1),
           "4n-tp32-pp1": (4, 32, 1)}

def command(a):
    nodes, tp, pp = LAYOUTS[a.layout]
    if not 0 <= a.rank < nodes:
        raise ValueError("rank must be in [0, nodes)")
    if a.spec and tp not in (8, 16):
        raise ValueError("DSpark TP24/32 not approved: verify draft GQA sharding first")
    if tp > 16 and not a.experimental_tp:
        raise ValueError("TP24/32 requires explicit --experimental-tp and kernel shape audit")
    if a.kv != "bfloat16":
        raise ValueError("SM80 baseline requires explicit BF16 latent KV")
    if a.spec and not a.draft:
        raise ValueError("local pinned draft path required")
    if a.spec and pp > 1 and not a.experimental_spec_pp:
        raise ValueError("DSpark+PP is unverified on SM80: require --experimental-spec-pp")
    if not 0.75 <= a.mem <= 0.96 or a.context < 1024 or a.seqs < 1 or a.batch_tokens<1:
        raise ValueError("invalid memory/context/seqs")
    cmd = ["vllm", "serve", a.model, "--served-model-name", "kimi-k31",
           "--host", a.bind, "--port", str(a.port), "--trust-remote-code",
           "--distributed-executor-backend", "mp", "--nnodes", str(nodes),
           "--node-rank", str(a.rank), "--master-addr", a.head,
           "--master-port", str(a.master_port), "--tensor-parallel-size", str(tp),
           "--pipeline-parallel-size", str(pp), "--dtype", "bfloat16",
           "--max-model-len", str(a.context), "--max-num-seqs", str(a.seqs),
           "--max-num-batched-tokens", str(a.batch_tokens),
           "--gpu-memory-utilization", str(a.mem), "--kv-cache-dtype", a.kv,
           "--attention-backend", "TRITON_MLA_SPARSE",
           "--tokenizer-mode", "kimi_k3", "--reasoning-parser", "kimi_k3", "--enable-auto-tool-choice", "--tool-call-parser", "kimi_k3",
           "--enable-prefix-caching" if a.prefix else "--no-enable-prefix-caching"]
    if a.rank:
        cmd += ["--headless"]
    if a.text_only:
        cmd += ["--language-model-only"]
    if a.graph == "eager":
        cmd += ["--enforce-eager"]
    else:
        cmd += ["--compilation-config", json.dumps({"cudagraph_mode":"FULL_DECODE_ONLY"})]
    if a.moe:
        cmd += ["--moe-backend", a.moe]
    if a.ep:
        cmd += ["--enable-expert-parallel"]
    if a.spec:
        cmd += ["--speculative-config", json.dumps({"method":"dspark", "model":a.draft,
                "num_speculative_tokens":a.spec, "draft_sample_method":"probabilistic",
                "rejection_sample_method":"block", "enable_adaptive_verification":False})]
    if a.api_key_env and not os.environ.get("VLLM_API_KEY"):
        raise ValueError("set VLLM_API_KEY")
    return cmd

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--draft")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--master-port", type=int, default=29501)
    p.add_argument("--context", type=int, default=36864)
    p.add_argument("--seqs", type=int, default=4)
    p.add_argument("--batch-tokens", type=int, default=4096)
    p.add_argument("--mem", type=float, default=.90)
    p.add_argument("--kv", choices=["bfloat16"], default="bfloat16")
    p.add_argument("--moe", choices=["auto","marlin"], default="marlin", help="verify MXFP4+SiTU+QDQ on SM80 before serving")
    p.add_argument("--graph", choices=["eager","decode"], default="eager")
    p.add_argument("--spec", type=int, choices=[0,3,4,5,7], default=0)
    for flag in ("prefix","ep","text-only","experimental-tp","experimental-spec-pp","api-key-env","run"):
        p.add_argument("--"+flag, action="store_true")
    p.add_argument("--iface", help="verified private network interface")
    p.add_argument("--mqa-ctas-per-sm", type=int, choices=[2,4,6,8,12,16], default=8)
    p.add_argument("--mla-splits", type=int, choices=[0,1,2,4,8,16,32], default=0, help="0 uses stock heuristic")
    return p

def main():
    p=parser(); a=p.parse_args()
    try: cmd=command(a)
    except ValueError as e: p.error(str(e))
    print(shlex.join(cmd), flush=True)
    if not a.run: return
    from verify_runtime import check_overlay, check_gpu
    check_overlay()
    check_gpu()
    if not a.iface: p.error("--iface required for actual run")
    if not pathlib.Path('/sys/class/net', a.iface).exists(): p.error("network interface not present")
    if not pathlib.Path(a.model, 'config.json').is_file(): p.error("local checkpoint missing")
    if a.spec and not pathlib.Path(a.draft, 'config.json').is_file(): p.error("local draft missing")
    if a.bind not in ('127.0.0.1','::1') and not os.environ.get('VLLM_API_KEY'):
        p.error("non-loopback API requires VLLM_API_KEY; use private firewall")
    env=dict(os.environ, NCCL_SOCKET_IFNAME=a.iface, GLOO_SOCKET_IFNAME=a.iface)
    env.setdefault('VLLM_ENGINE_READY_TIMEOUT_S','3600')
    env.setdefault('NCCL_DEBUG','WARN')
    env['KIMI_SM80_MQA_CTAS_PER_SM']=str(a.mqa_ctas_per_sm)
    env['KIMI_SM80_MLA_SPLITS']=str(a.mla_splits)
    os.execvpe(cmd[0],cmd,env)

if __name__=='__main__': main()
