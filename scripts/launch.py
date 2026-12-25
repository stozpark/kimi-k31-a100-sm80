#!/usr/bin/env python3
"""Render a guarded multi-node vLLM command; experimental until GPU parity passes."""
import argparse
import json
import os
import pathlib
import shlex
import shutil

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
    if a.fused_kda_verify and not a.spec:
        raise ValueError("fused KDA verification requires DSpark")
    if (a.fused_moe or a.moe_mma) and a.moe != "marlin":
        raise ValueError("SM80 custom MoE requires Marlin packed weights")
    if a.fused_moe and a.moe_mma:
        raise ValueError("choose either --fused-moe or --moe-mma, not both")
    qdq_tuning = (a.qdq_input_config != "stock" or a.qdq_epilogue_config != "stock"
                  or a.qdq_round != "stock" or a.marlin_route_align)
    if qdq_tuning and not (a.moe == "marlin" and a.marlin_situ_qdq
                           and not a.fused_moe and not a.moe_mma and a.seqs == 1):
        raise ValueError("QDQ/align tuning requires C1 Marlin SiTU-QDQ, no custom MoE")
    if a.marlin_route_align and (a.ep or tp != 8):
        raise ValueError("active-route alignment is qualified for testing on TP8 without EP only")
    if a.markov_block != 2048 and not (a.spec and a.fused_markov and a.seqs == 1):
        raise ValueError("Markov tile tuning needs C1 fused Markov speculation")
    if a.moe_mma and tp not in (8,16):
        raise ValueError("SM80 MMA MoE is qualified for testing on TP8/16 only")
    if a.kda_prefill_plan != "off" and (a.graph != "eager" or tp != 8
            or pp not in (3,4) or a.seqs != 1 or not a.text_only or a.ep
            or a.pp_static != "off" or a.prefill_shard != "off"
            or a.prefill_local_pair != "off" or a.prefill_paged_kv != "off"):
        raise ValueError("KDA prefill plan requires isolated eager C1 TP8 PP3/4 text")
    if a.native_kda and a.spec:
        raise ValueError("native fused KDA is non-speculative only")
    if a.draft_head != "none" and not a.spec:
        raise ValueError("draft-head quantization requires DSpark")
    if a.draft_head != "none" and a.draft_tp not in (None,tp):
        raise ValueError("quantized shared draft head requires draft TP=target TP")
    if a.draft_mode != "probabilistic-block" and not a.spec:
        raise ValueError("draft mode requires speculation")
    if a.draft_local_greedy and not (a.spec and a.draft_mode == "greedy-standard" and
            tp == 8 and a.seqs == 1 and a.draft_tp in (None,8) and a.text_only):
        raise ValueError("local greedy requires C1 TP8, --text-only, greedy-standard, draft TP8")
    if a.draft_local_greedy and a.fused_markov:
        raise ValueError("local greedy replaces fused probabilistic Markov path")
    if a.tp_ar != "auto" and tp != 8:
        raise ValueError("explicit TP AR policy is restricted to TP8")
    if (a.ar_threads or a.ar_blocks or a.ar_algo != "auto") and (tp != 8 or a.tp_ar == "nccl"):
        raise ValueError("custom AR tuning needs node-local TP8 and custom/auto backend")
    if a.fused_markov and not a.spec:
        raise ValueError("fused Markov requires DSpark")
    if a.native_kda and tp not in (8,16):
        raise ValueError("native KDA TP8/16 only in this candidate")
    if a.draft_tp not in (None,1,tp):
        raise ValueError("draft TP must be 1 or target TP")
    if a.pp_layers:
        parts=[int(x) for x in a.pp_layers.split(",")]
        if len(parts)!=pp or min(parts)<1 or sum(parts)!=93:
            raise ValueError("PP layer partition must contain PP positive counts summing to 93")
    if a.pp_fused_pack and a.pp_static not in ("packed", "graph"):
        raise ValueError("fused packing requires --pp-static packed/graph")
    if a.pp_static == "overlap":
        if (tp != 8 or pp not in (3,4) or a.graph != "eager"
                or not 9 <= a.pp_static_rows <= 16384
                or a.ep or a.pp_pack_sampled or a.pp_fused_pack):
            raise ValueError("PP overlap requires eager TP8 PP3/4, 9..16384 rows, no EP/sample/fused pack")
    elif not 1 <= a.pp_static_rows <= 8:
        raise ValueError("non-overlap static PP supports only 1..8 rows")
    if a.pp_static != "off":
        if pp <= 1 or tp not in (8, 16) or a.seqs != 1 or not a.text_only:
            raise ValueError("static PP requires PP>1, TP8/16, C1 and --text-only")
        if a.pp_static_rows > a.batch_tokens or a.pp_static_rows < a.spec+1:
            raise ValueError("static PP rows must cover spec width+1 and fit batch tokens")
        if a.draft_tp not in (None, tp):
            raise ValueError("static PP qualification requires draft TP=target TP")
    elif a.pp_pack_sampled:
        raise ValueError("packed sampled broadcast requires an enabled static PP transport")
    if a.spec and not a.draft:
        raise ValueError("local pinned draft path required")
    if a.spec and pp > 1 and not a.experimental_spec_pp:
        raise ValueError("DSpark+PP is unverified on SM80: require --experimental-spec-pp")
    if getattr(a, "paged_owner_trial", False) and (
            a.prefill_paged_kv != "guarded" or a.prefill_shard != "guarded-rows"
            or not a.prefill_key_reuse or not a.text_only):
        raise ValueError("paged-owner-trial requires guarded paged KV, guarded-rows, key reuse and text-only")
    fast = getattr(a, "image_fast_prefill", False)
    if getattr(a, "adaptive_trial", False) and not a.adaptive_spec:
        raise ValueError("--adaptive-trial requires --adaptive-spec")
    if getattr(a, "adaptive_spec", False) and (
            a.spec != 4 or a.draft_mode not in ("greedy-standard","probabilistic-standard") or a.seqs != 1
            or a.fused_markov or a.pp_static != "off"
            or a.fused_kda_verify or tp != 8 or pp not in (3,4)):
        raise ValueError("adaptive-spec needs synchronous C1 TP8 PP3/4 spec4 standard rejection, no fused Markov/KDA or static PP")
    if getattr(a,"small_m_tile","auto") != "auto" and not (
            tp == 8 and not a.ep and a.seqs == 1 and a.moe == "marlin"
            and a.marlin_situ_qdq and not a.moe_mma and not a.fused_moe):
        raise ValueError("small-m-tile requires TP8 C1 Marlin SiTU QDQ without EP or custom MoE")
    if getattr(a,"small_m_warps",4) != 4 and not a.marlin_route_align:
        raise ValueError("small-m-warps requires --marlin-route-align")
    if a.tp_indexer_shard != "off" and (tp != 8 or pp not in (3,4)
            or a.seqs != 1 or not a.spec or (not a.text_only and not fast) or a.ep
            or a.mqa_pair or a.pp_static != "off"):
        raise ValueError("TP indexer sharding requires C1 TP8 PP3/4 text or image-fast DSpark, no EP/pair/static PP")
    if getattr(a, "decode_direct_select", False) and not (a.tp_indexer_shard.startswith("context-merge") or a.tp_indexer_shard == "rows-guarded"):
        raise ValueError("--decode-direct-select requires rows-guarded or context-merge")
    if fast and (getattr(a, "image_stock_prefill", False) or a.text_only
                 or a.prefill_shard not in ("guarded-rows", "shadow-rows")
                 or not a.prefill_key_reuse or a.prefill_score_block or a.prefill_direct_bf16
                 or a.prefill_dynamic_certificate or a.prefill_long_context_only
                 or a.prefill_audit_scope is not None or a.tp_indexer_shard not in (
                     "off", "rows-guarded", "context-merge-balanced-offset")):
        raise ValueError("image-fast-prefill requires vision, row mode and key reuse with supported guarded decode")
    if getattr(a, "image_route_stats", False) and not fast and not getattr(a, "image_stock_prefill", False):
        raise ValueError("--image-route-stats requires an image routing mode")
    mm_stock = getattr(a, "image_stock_prefill", False)
    if mm_stock and (a.text_only or a.prefill_shard != "guarded-rows"
                     or a.tp_indexer_shard != "off" or a.prefill_score_block
                     or a.prefill_direct_bf16):
        raise ValueError("image-stock-prefill requires guarded-rows without text-only, decode sharding, streaming or direct BF16")
    multi = getattr(a, "multi_seq_fallback", False)
    batch = getattr(a, "multi_seq_prefill", False)
    if batch and (multi or not fast):
        raise ValueError("--multi-seq-prefill requires image-fast and excludes --multi-seq-fallback")
    if (batch or multi) and not (2 <= a.seqs <= 8 and (fast or mm_stock)
                      and (a.prefill_shard == "guarded-rows" or (batch and a.prefill_shard == "shadow-rows")) and a.prefill_key_reuse
                      and a.prefill_paged_kv == "off"
                      and not a.prefill_long_context_only and not a.prefill_dynamic_certificate
                      and a.prefill_audit_scope is None and a.tp_indexer_shard == "off"
                      and not a.mqa_pair and not a.mqa_direct_bf16
                      and not getattr(a, "decode_single_page", False)):
        raise ValueError("multi-sequence routing needs 2..8 seqs, image routing, guarded-rows + key reuse, stock decode indexing and no paged KV")
    if a.prefill_shard != "off" and (tp != 8 or pp not in (3,4)
            or (a.seqs != 1 and not (multi or batch)) or (not a.text_only and not mm_stock and not fast) or a.ep or a.pp_static != "off"
            or (a.prefill_shard.startswith("shadow") and a.graph != "eager")):
        raise ValueError("Prefill sharding requires --text-only or an image routing mode, C1 or a multi-sequence mode, TP8 PP3/4, no EP/static PP; shadow requires eager")
    if (a.prefill_direct_bf16 or a.prefill_key_reuse) and a.prefill_shard == "off":
        raise ValueError("prefill codec/key reuse requires an explicit prefill sharding mode")
    if a.prefill_local_pair != "off" and (tp != 8 or pp not in (3,4)
            or a.seqs != 1 or not a.text_only or a.ep or a.pp_static != "off"
            or a.prefill_shard != "off" or a.prefill_paged_kv != "off"
            or (a.prefill_local_pair == "shadow" and a.graph != "eager")):
        raise ValueError("local pair requires isolated C1 TP8 PP3/4 text; shadow requires eager")
    if a.prefill_dynamic_certificate and (a.prefill_shard not in ("shadow-rows", "guarded-rows")
            or a.prefill_score_block or a.prefill_fused_score):
        raise ValueError("dynamic certificate requires dense row sharding")
    if a.prefill_regression_trace and (a.graph != "eager" or not a.nsys_output
            or tp != 8 or pp not in (3,4) or a.seqs != 1 or not a.text_only or a.ep
            or a.prefill_shard.startswith("shadow") or a.prefill_local_pair == "shadow"
            or a.prefill_window_profile != "off"
            or a.pp_layer_profile or a.prefill_paged_kv != "off"):
        raise ValueError("prefill regression trace requires isolated eager C1 TP8 PP3/4 Nsight run")
    if a.prefill_score_block and a.prefill_shard not in ("shadow-rows", "guarded-rows"):
        raise ValueError("streaming prefill selection requires strict row fallback mode")
    if a.prefill_fused_score and (not a.prefill_score_block or a.prefill_key_reuse):
        raise ValueError("fused prefill score requires score block and excludes paired key reuse")
    if a.prefill_long_context_only and (a.prefill_shard not in ("shadow-rows", "guarded-rows")
            or not a.prefill_key_reuse or a.prefill_direct_bf16
            or a.prefill_score_block or a.prefill_fused_score):
        raise ValueError("long-context policy requires isolated paired row sharding")
    if (a.c1_indexer_workspace or a.memory_report) and (tp != 8 or pp not in (3,4)
            or a.seqs != 1 or not a.text_only or a.ep):
        raise ValueError("memory experiment requires C1 TP8 PP3/4 text, no EP")
    if a.pp_profile_components and (not a.pp_layer_profile or a.pp_profile_phase != "prefill"):
        raise ValueError("component profiling requires a prefill layer profile")
    if getattr(a, "decode_components", False) and (
            not a.pp_layer_profile or a.pp_profile_phase != "decode"):
        raise ValueError("--decode-components requires a decode layer profile")
    if a.pp_layer_profile:
        low, high = a.pp_profile_context
        if (a.graph != "eager" or a.seqs != 1 or not a.text_only
                or tp != 8 or pp not in (3,4) or a.ep or a.pp_static != "off"
                or a.prefill_window_profile != "off" or a.prefill_shard.startswith("shadow")
                or a.prefill_paged_kv == "shadow" or a.prefill_local_pair == "shadow"
                or a.tp_indexer_audit or a.nsys_output
                or not 1 <= a.pp_profile_every <= 1000000
                or not 1 <= a.pp_profile_limit <= 1000000
                or not 0 <= low <= high <= 2**30 or len(a.pp_layer_profile)>128):
            raise ValueError("PP layer profiling requires separate eager C1 TP8 PP3/4 text run with valid sampling settings")
    if a.prefill_audit_scope is not None:
        limit, low, high = a.prefill_audit_scope
        if (not (a.prefill_shard.startswith("shadow") or a.prefill_local_pair == "shadow")
                or not 1 <= limit <= 1000000
                or not 1 <= low <= high <= 2**30):
            raise ValueError("audit scope requires shadow and valid LIMIT MIN_WIDTH MAX_WIDTH")
    if a.prefill_window_profile != "off" and (a.graph != "eager" or not a.text_only
            or a.seqs != 1 or tp != 8 or pp not in (3,4) or a.ep or a.prefill_paged_kv != "off"):
        raise ValueError("window profiling requires eager C1 text TP8 PP3/4 dense prefill")
    if a.prefill_paged_kv != "off" and (tp != 8 or pp not in (3,4)
            or a.seqs != 1 or (not a.text_only and not fast) or a.ep or a.pp_static != "off"
            or (a.prefill_shard != "off" and (
                a.prefill_shard != a.prefill_paged_kv + "-rows"
                or not a.prefill_key_reuse or a.prefill_score_block
                or a.prefill_direct_bf16 or a.prefill_long_context_only
                or a.prefill_audit_scope is not None or a.prefill_dynamic_certificate))
            or (a.prefill_paged_kv == "shadow" and a.graph != "eager")):
        raise ValueError("paged prefill requires C1 TP8 PP3/4 text, no EP/static PP, standalone or matching row mode with key reuse; shadow requires eager")
    if a.tp_indexer_audit and (a.graph != "eager" or a.tp_indexer_shard not in ("rows-guarded", "context-merge", "context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset")):
        raise ValueError("TP indexer audit requires eager execution and a guarded sharding mode")
    if getattr(a, "decode_single_page", False) and (a.mqa_pair or a.tp_indexer_shard != "off"):
        raise ValueError("single-page decode requires unpaired stock TP indexing")
    if a.mqa_direct_bf16 and (a.mqa_pair or a.tp_indexer_shard not in ("off", "rows-guarded")):
        raise ValueError("direct BF16 codec requires unpaired stock or guarded rows")
    if not 0.75 <= a.mem <= 0.97 or a.context < 1024 or a.seqs < 1 or a.batch_tokens<1:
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
           "--mamba-ssm-cache-dtype", "float32",
           "--additional-config", json.dumps({"decode_backend":"auto","kda_decode_backend":"native" if a.native_kda else "triton"}),
           "--tokenizer-mode", "kimi_k3", "--reasoning-parser", "kimi_k3", "--enable-auto-tool-choice", "--tool-call-parser", "kimi_k3",
           "--enable-prefix-caching" if a.prefix else "--no-enable-prefix-caching"]
    if a.prefix or a.decode_qualification:
        cmd += ["--enable-prompt-tokens-details"]
    if a.decode_qualification:
        if a.bind not in ("127.0.0.1","::1"):
            raise ValueError("decode qualification is restricted to a private loopback test server")
        cmd += ["--logprobs-mode","raw_logprobs","--per-request-spec-decode-metrics","detailed","--cudagraph-metrics"]
    if getattr(a, "adaptive_trial", False):
        cls = ("ProbabilisticBudgetScheduler" if a.draft_mode == "probabilistic-standard"
               else "SM80BudgetScheduler")
        cmd += ["--no-async-scheduling", "--scheduler-cls",
                "vllm.v1.core.sched.sm80_budget." + cls]
    elif getattr(a,"adaptive_spec",False):
        import warnings
        warnings.warn("--adaptive-spec suspended after worker token-count failure. "
                      "Using synchronous fixed spec4.", RuntimeWarning, stacklevel=2)
        cmd += ["--no-async-scheduling"]
    if a.nsys_output:
        if a.nsys_delay < 0 or a.nsys_steps < 1:
            raise ValueError("invalid Nsight capture iteration bounds")
        cmd += ["--profiler-config", json.dumps({"profiler":"cuda", "delay_iterations":a.nsys_delay, "max_iterations":a.nsys_steps})]
    if a.rank:
        cmd += ["--headless"]
    if a.text_only:
        cmd += ["--language-model-only"]
    if a.graph == "eager":
        cmd += ["--enforce-eager"]
    else:
        config={"cudagraph_mode":"FULL_DECODE_ONLY"}
        if a.seqs<=8:
            config["decode_cudagraph_capture_request_sizes"]=list(range(1,a.seqs+1))
        cmd += ["--compilation-config",json.dumps(config)]
    if a.moe:
        cmd += ["--moe-backend", a.moe]
    if a.ep:
        cmd += ["--enable-expert-parallel"]
    if a.tp_ar == "nccl":
        cmd += ["--disable-custom-all-reduce"]
    if a.spec:
        proposal, rejection = a.draft_mode.split("-")
        spec={"method":"dspark", "model":a.draft,
              "num_speculative_tokens":a.spec,"draft_sample_method":proposal,
              "rejection_sample_method":rejection,"enable_adaptive_verification":False,
              "draft_tensor_parallel_size":a.draft_tp or tp,
              "kv_cache_dtype":"bfloat16"}
        if a.draft_head == "fp8":
            spec["draft_lm_head_quantization"]="fp8"
        if a.draft_attention != "auto":
            spec["attention_backend"]=a.draft_attention
        cmd += ["--speculative-config",json.dumps(spec)]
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
    p.add_argument("--draft-tp",type=int)
    p.add_argument("--draft-mode",choices=["probabilistic-block","probabilistic-standard","greedy-standard"],default="probabilistic-block",help="lossless proposal/rejection pairs only")
    p.add_argument("--draft-local-greedy",action="store_true",help="C1 TP8 vocab-sharded greedy Markov candidate")
    p.add_argument("--draft-head",choices=["none","fp8"],default="none",help="opt-in FP8 W8A16 drafter LM head; target unchanged")
    p.add_argument("--draft-attention",choices=["auto","FLASH_ATTN","TRITON_MLA"],default="auto")
    p.add_argument("--c1-indexer-workspace", action="store_true",
                   help="experimental exact C1 gather workspace cap; retain stock logits/fallback reserve")
    p.add_argument("--memory-report", action="store_true",
                   help="debug allocator and graph memory breakdown, fresh profiling only")
    p.add_argument("--pp-layer-profile", metavar="LABEL", help="debug-only layer event profile; unique label per run")
    p.add_argument("--decode-qualification",action="store_true",
                   help="diagnostic only: pinned scheduler trace and detailed request metrics")
    p.add_argument("--decode-components", action="store_true",
                   help="experimental eager decode module timings; missing hooks are null")
    p.add_argument("--pp-profile-components", action="store_true",
                   help="include nested attention/MLP/indexer timing in sampled prefill layer profile")
    p.add_argument("--pp-profile-phase", choices=["prefill","decode"], default="prefill")
    p.add_argument("--pp-profile-every", type=int, default=1)
    p.add_argument("--pp-profile-limit", type=int, default=16)
    p.add_argument("--pp-profile-context", type=int, nargs=2, default=[0,1048576], metavar=("MIN","MAX"))
    p.add_argument("--pp-layers",help="comma-separated explicit layer counts, sum=93")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--master-port", type=int, default=29501)
    p.add_argument("--context", type=int, default=36864)
    p.add_argument("--multi-seq-prefill", action="store_true",
                   help="experimental concurrent per-row image/text prefill on 2..8 slots")
    p.add_argument("--multi-seq-fallback", action="store_true",
                   help="experimental 2..8 sequences, only accelerate isolated fresh prefills")
    p.add_argument("--seqs", type=int, default=4)
    p.add_argument("--batch-tokens", type=int, default=4096)
    p.add_argument("--mem", type=float, default=.90)
    p.add_argument("--kv", choices=["bfloat16"], default="bfloat16")
    p.add_argument("--moe", choices=["auto","marlin"], default="marlin", help="verify MXFP4+SiTU+QDQ on SM80 before serving")
    p.add_argument("--graph", choices=["eager","decode"], default="eager")
    p.add_argument("--spec", type=int, choices=list(range(8)), default=0)
    for flag in ("prefix","ep","text-only","experimental-tp","experimental-spec-pp","api-key-env","run",
                 "native-kda","fused-markov","pack-dsa","fused-moe","fused-kda-verify","marlin-situ-qdq"):
        p.add_argument("--"+flag, action="store_true")
    p.add_argument("--iface", help="verified private network interface")
    p.add_argument("--pp-static", choices=["off","direct","packed","graph","overlap"], default="off",
                   help="experimental metadata-free C1 NCCL PP; GPU parity required")
    p.add_argument("--pp-static-rows", type=int, default=8,
                   help="1..8 for small static modes; 9..16384 for eager overlap, <= batch tokens")
    p.add_argument("--pp-fused-pack", action="store_true",
                   help="one-launch Triton packing/unpacking; compare against copies")
    p.add_argument("--pp-pack-sampled", action="store_true",
                   help="opt-in packed sampled tokens/counts broadcast; drafts remain separate")
    p.add_argument("--nsys-output", help="opt-in Nsight Systems capture prefix; node rank appended")
    p.add_argument("--nsys-delay", type=int, default=8, help="skip worker steps before capture")
    p.add_argument("--nsys-steps", type=int, default=20, help="maximum captured worker steps")
    p.add_argument("--mqa-pair",action="store_true",help="reuse same-request KV tile across two verify queries")
    p.add_argument("--tp-indexer-shard", choices=["off","rows","rows-compact","rows-guarded","context","context-merge","context-merge-fused","context-merge-balanced", "context-merge-balanced-offset"], default="off",
                   help="experimental DSA decode: guarded rows/context-merge preserve stock on ambiguous boundaries")
    p.add_argument("--adaptive-trial", action="store_true",
                   help="opt into the revised synchronous scheduler for GPU validation")
    p.add_argument("--adaptive-spec", action="store_true", help="suspended, falls back to synchronous fixed spec4")
    p.add_argument("--small-m-tile", choices=("auto","64x128","128x64","128x128"), default="auto",
                   help="experimental MXFP4 GEMM thread K x N for <=8 input tokens")
    p.add_argument("--small-m-warps", type=int, choices=[1,2,4], default=4)
    p.add_argument("--image-fast-prefill", action="store_true",
                   help="experimental C1 row sharding after image embedding; unknown requests use stock")
    p.add_argument("--image-route-stats", action="store_true",
                   help="log prefill window counts per worker step without prompt data")
    p.add_argument("--decode-direct-select", action="store_true",
                   help="write certified/fallback selection directly into decode output")
    p.add_argument("--image-stock-prefill", action="store_true",
                   help="C1: keep vision enabled, shard only known text requests")
    p.add_argument("--prefill-shard", choices=["off","shadow","guarded","shadow-rows","guarded-rows"], default="off",
                   help="experimental TP8 pure-prefill row sharding; shadow returns stock, guarded requires GPU/model qualification")
    p.add_argument("--prefill-direct-bf16", action="store_true",
                   help="experimental exact E4M3FN bit conversion for sharded prefill candidate only")
    p.add_argument("--prefill-key-reuse", action="store_true",
                   help="experimental paired query key tile reuse in sharded prefill candidate")
    p.add_argument("--prefill-local-pair", choices=["off","shadow","active"], default="off",
                   help="independent rank-local paired scorer with original native topk; width >=256K")
    p.add_argument("--prefill-dynamic-certificate", action="store_true",
                   help="experimental dense prefill certificate with runtime width/tile count")
    p.add_argument("--prefill-regression-trace", action="store_true",
                   help="Nsight-only NVTX ranges for stock/guarded dense prefill; no extra sync")
    p.add_argument("--prefill-long-context-only", action="store_true",
                   help="initial measured-shape policy: paired TP8 row shard only, width 256K..1M, 16..128 rows")
    p.add_argument("--prefill-audit-scope", type=int, nargs=3, metavar=("LIMIT","MIN_WIDTH","MAX_WIDTH"),
                   help="shadow only: first LIMIT eligible windows per layer per worker lifetime in width range")
    p.add_argument("--prefill-window-profile", choices=["off","shape","live"], default="off",
                   help="debug cumulative dense prefill histograms; live adds device sync")
    p.add_argument("--prefill-score-block", type=int, choices=[0,8192,16384,32768,65536,131072], default=0,
                   help="experimental bounded exact prefill selection; active for width >= 4 blocks")
    p.add_argument("--prefill-fused-score", action="store_true",
                   help="experimental score/threshold compaction, requires score block; no paired key reuse")
    p.add_argument("--paged-owner-trial", action="store_true",
                   help="enable guarded paired page owners after isolated shadow validation")
    p.add_argument("--prefill-paged-kv", choices=["off","shadow","guarded"], default="off",
                   help="experimental rank-local FP8 paged prefill; shadow returns stock; paired guarded dispatch requires --paged-owner-trial")
    p.add_argument("--tp-indexer-audit", action="store_true", help="eager-only shadow audit; return stock indices, not candidate")
    p.add_argument("--decode-single-page", action="store_true",
                   help="experimental SM80 unpaired decode, aligned tile page lookup")
    p.add_argument("--mqa-direct-bf16", action="store_true",
                   help="opt-in exact FP8 byte to BF16 decode, rank-local or guarded rows")
    p.add_argument("--tp-ar",choices=["auto","custom","nccl"],default="auto")
    p.add_argument("--ar-threads",type=int,choices=[128,256,512])
    p.add_argument("--ar-blocks",type=int,choices=[8,16,24,36])
    p.add_argument("--ar-algo",choices=["auto","1stage","2stage"],default="auto")
    p.add_argument("--mqa-ctas-per-sm", type=int, choices=[2,4,6,8,12,16], default=8)
    p.add_argument("--fusion-plan",help="JSON plan from select_dual_fusion; same path on every rank")
    p.add_argument("--moe-mma", action="store_true", help="experimental grouped BF16 Tensor Core MXFP4 MoE")
    p.add_argument("--mma-n", type=int, choices=[32,64], default=32)
    p.add_argument("--mma-k", type=int, choices=[32,64,128], default=64)
    p.add_argument("--mma-split-w13", type=int, choices=[1,2,4,8], default=2)
    p.add_argument("--mma-split-w2", type=int, choices=[1,2,4,8], default=2)
    p.add_argument("--mma-warps", type=int, choices=[4,8], default=4)
    p.add_argument("--qdq-input-config", choices=["stock","4,512,2","1,64,1","1,128,1",
                   "1,256,1","1,512,2","2,128,1","2,256,2"], default="stock",
                   help="low-M input QDQ BLOCK_M,BLOCK_K,warps")
    p.add_argument("--qdq-epilogue-config", choices=["stock","128,4","32,1","64,1",
                   "128,1","128,2","256,2","256,4"], default="stock",
                   help="SiTU-QDQ output tile,warps")
    p.add_argument("--qdq-round", choices=["stock","input","epilogue","both"], default="stock",
                   help="experimental directly rounded E4M3 decode; bitwise parity required")
    p.add_argument("--marlin-route-align", action="store_true",
                   help="experimental active-route-only TP8 alignment")
    p.add_argument("--markov-block", type=int, choices=[512,1024,2048,4096], default=2048)
    p.add_argument("--moe-tile-n",type=int,choices=[16,32,64],default=32)
    p.add_argument("--moe-tile-k",type=int,choices=[32,64,128],default=64)
    p.add_argument("--moe-route-group",type=int,choices=[1,2,4,8,16,32],default=2)
    p.add_argument("--kda-prefill-plan", choices=["off","metadata","metadata-store"], default="off",
                   help="experimental C1 KDA exact scheduler chunk metadata; metadata-store also eliminates Akk pre-zero")
    p.add_argument("--kda-prep",choices=["vector","serial"],default="vector")
    p.add_argument("--kda-v-tile",type=int,choices=[4,8,16,32],default=8)
    p.add_argument("--mla-vector-reduce",action="store_true",help="opt-in vectorized split merge after parity")
    p.add_argument("--mla-splits", type=int, choices=[0,1,2,4,8,16,32], default=0, help="0 uses stock heuristic")
    return p

def main():
    p=parser(); a=p.parse_args()
    try: cmd=command(a)
    except ValueError as e: p.error(str(e))
    print(shlex.join(cmd), flush=True)
    if not a.run: return
    from verify_runtime import check_overlay, check_gpu
    verified = check_overlay()
    if a.decode_qualification:
        from install_decode_trace import SCHEDULER, TRACE_SHA256
        import hashlib
        scheduler = pathlib.Path(verified["source"])/SCHEDULER
        if hashlib.sha256(scheduler.read_bytes()).hexdigest() != TRACE_SHA256:
            p.error("install exact decode scheduler trace in the disposable serving environment first")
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
    env['KIMI_SM80_DECODE_TRACE']='1' if a.decode_qualification else '0'
    env['KIMI_SM80_DECODE_SINGLE_PAGE']='1' if a.decode_single_page else '0'
    env['KIMI_SM80_MQA_PAIR']='1' if a.mqa_pair else '0'
    env['KIMI_SM80_TP_INDEXER_SHARD']=a.tp_indexer_shard
    env['KIMI_SM80_TP_INDEXER_AUDIT']='1' if a.tp_indexer_audit else '0'
    env['KIMI_SM80_C1_INDEXER_WORKSPACE']='1' if a.c1_indexer_workspace else '0'
    env['KIMI_SM80_MEMORY_REPORT']='1' if a.memory_report else '0'
    if a.c1_indexer_workspace or a.memory_report:
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
        env['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS']='1'
    env['KIMI_SM80_IMAGE_STATS']='1' if a.image_route_stats else '0'
    env['KIMI_SM80_DIRECT_SELECT']='1' if a.decode_direct_select else '0'
    env['KIMI_SM80_MULTI_SEQ_FALLBACK']='2' if a.multi_seq_prefill else '1' if a.multi_seq_fallback else '0'
    env['KIMI_SM80_IMAGE_STOCK']='2' if a.image_fast_prefill else '1' if a.image_stock_prefill else '0'
    env['KIMI_SM80_PREFILL_SHARD']=a.prefill_shard
    env['KIMI_SM80_PREFILL_DIRECT_BF16']='1' if a.prefill_direct_bf16 else '0'
    env['KIMI_SM80_PREFILL_KEY_REUSE']='1' if a.prefill_key_reuse else '0'
    env['KIMI_SM80_PREFILL_LONG_CONTEXT_ONLY']='1' if a.prefill_long_context_only else '0'
    env['KIMI_SM80_PREFILL_LOCAL_PAIR']=a.prefill_local_pair
    env['KIMI_SM80_PREFILL_DYNAMIC_CERTIFICATE']='1' if a.prefill_dynamic_certificate else '0'
    env['KIMI_SM80_PREFILL_REGRESSION_TRACE']='1' if a.prefill_regression_trace else '0'
    env['KIMI_SM80_PREFILL_AUDIT_SCOPE']=':'.join(map(str,a.prefill_audit_scope)) if a.prefill_audit_scope is not None else 'off'
    env['KIMI_SM80_PREFILL_WINDOW_PROFILE']=a.prefill_window_profile
    env['KIMI_SM80_PP_LAYER_PROFILE']=json.dumps(dict(label=a.pp_layer_profile,phase=a.pp_profile_phase,every=a.pp_profile_every,limit=a.pp_profile_limit,low=a.pp_profile_context[0],high=a.pp_profile_context[1],components=a.pp_profile_components or a.decode_components),sort_keys=True) if a.pp_layer_profile else 'off'
    env['KIMI_SM80_PREFILL_SCORE_BLOCK']=str(a.prefill_score_block)
    env['KIMI_SM80_PREFILL_FUSED_SCORE']='1' if a.prefill_fused_score else '0'
    env['KIMI_SM80_PAGED_OWNER_TRIAL']='1' if a.paged_owner_trial else '0'
    env['KIMI_SM80_PREFILL_PAGED_KV']=a.prefill_paged_kv
    env['KIMI_SM80_MQA_DIRECT_BF16']='1' if a.mqa_direct_bf16 else '0'
    if a.tp_indexer_shard != 'off' or a.mqa_direct_bf16 or a.prefill_shard != 'off' or a.prefill_paged_kv != 'off' or a.prefill_local_pair != 'off':
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
        env['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS']='1'
    env['KIMI_SM80_DRAFT_LOCAL_GREEDY']='1' if a.draft_local_greedy else '0'
    for key,value in [('KIMI_SM80_AR_THREADS',a.ar_threads),('KIMI_SM80_AR_BLOCKS',a.ar_blocks),('VLLM_CUSTOM_ALLREDUCE_ALGO',None if a.ar_algo=='auto' else a.ar_algo)]:
        if value is None: env.pop(key,None)
        else: env[key]=str(value)
    env['KIMI_SM80_TP_AR']=a.tp_ar
    env['KIMI_SM80_MQA_CTAS_PER_SM']=str(a.mqa_ctas_per_sm)
    env['KIMI_SM80_MLA_SPLITS']=str(a.mla_splits)
    env['KIMI_SM80_MLA_VECTOR_REDUCE']='1' if a.mla_vector_reduce else '0'
    env['KIMI_SM80_NATIVE_KDA']='1' if a.native_kda else '0'
    env['KIMI_SM80_FUSED_MARKOV']='1' if a.fused_markov else '0'
    env['KIMI_SM80_PACK_DSA']='1' if a.pack_dsa else '0'
    env['KIMI_SM80_FUSED_MOE']='1' if a.fused_moe else '0'
    env['KIMI_SM80_MOE_MMA']='1' if a.moe_mma else '0'
    env['KIMI_SM80_MMA_N']=str(a.mma_n)
    env['KIMI_SM80_MMA_K']=str(a.mma_k)
    env['KIMI_SM80_MMA_SPLIT_W13']=str(a.mma_split_w13)
    env['KIMI_SM80_MMA_SPLIT_W2']=str(a.mma_split_w2)
    env['KIMI_SM80_MMA_WARPS']=str(a.mma_warps)
    if a.moe_mma:
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
    env['KIMI_SM80_MARLIN_SITU_QDQ']='1' if a.marlin_situ_qdq else '0'
    env['KIMI_SM80_QDQ_INPUT']=a.qdq_input_config
    env['KIMI_SM80_QDQ_EPILOGUE']=a.qdq_epilogue_config
    env['KIMI_SM80_QDQ_ROUND']=a.qdq_round
    env['KIMI_SM80_SMALL_M_TILE']=a.small_m_tile
    env['KIMI_SM80_ALIGN_WARPS']=str(a.small_m_warps)
    env['KIMI_SM80_MARLIN_ALIGN']='1' if a.marlin_route_align else '0'
    env['KIMI_SM80_MARKOV_BLOCK']=str(a.markov_block)
    if (a.qdq_input_config != 'stock' or a.qdq_epilogue_config != 'stock'
            or a.qdq_round != 'stock' or a.marlin_route_align or a.markov_block != 2048):
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
    env['KIMI_SM80_FUSED_KDA_VERIFY']='1' if a.fused_kda_verify else '0'
    env['KIMI_SM80_MOE_TILE_N']=str(a.moe_tile_n)
    env['KIMI_SM80_MOE_TILE_K']=str(a.moe_tile_k)
    env['KIMI_SM80_MOE_ROUTE_GROUP']=str(a.moe_route_group)
    env['KIMI_SM80_KDA_V_TILE']=str(a.kda_v_tile)
    env['KIMI_SM80_KDA_PREFILL_PLAN']=a.kda_prefill_plan
    if a.kda_prefill_plan != 'off':
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
    env['KIMI_SM80_KDA_PREP']=a.kda_prep
    env.pop('KIMI_SM80_FUSION_PLAN',None)
    if a.fusion_plan:
        plan=pathlib.Path(a.fusion_plan).resolve()
        if not plan.is_file():
            p.error("fusion plan missing")
        env['KIMI_SM80_FUSION_PLAN']=str(plan)
    env['VLLM_PP_TRANSPORT']='nccl'
    env['KIMI_SM80_STATIC_PP']=a.pp_static
    env['KIMI_SM80_STATIC_PP_ROWS']=str(a.pp_static_rows)
    if a.pp_static == 'overlap':
        # Set before any NCCL communicator is initialized.
        env['NCCL_LAUNCH_ORDER_IMPLICIT']='1'
        env['NCCL_LAUNCH_RACE_FATAL']='1'
    env['KIMI_SM80_PP_FUSED_PACK']='1' if a.pp_fused_pack else '0'
    if a.pp_static != 'off':
        # Re-profile memory: raw comms and graph pools change the budget.
        env['VLLM_ENABLE_STARTUP_PLAN']='0'
    env['KIMI_SM80_PP_PACK_SAMPLED']='1' if a.pp_pack_sampled else '0'
    if a.pp_layers:
        env['VLLM_PP_LAYER_PARTITION']=a.pp_layers
    else:
        env.pop('VLLM_PP_LAYER_PARTITION',None)
    if a.nsys_output:
        nsys=shutil.which('nsys')
        if not nsys: p.error('nsys is not installed in the serving environment')
        prefix=pathlib.Path(a.nsys_output).expanduser().resolve()
        prefix=prefix.with_name(prefix.name+f'-node{a.rank}')
        prefix.parent.mkdir(parents=True,exist_ok=True)
        if any(prefix.parent.glob(prefix.name+'*')):
            p.error('Nsight output prefix already exists; choose a fresh run label')
        env['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
        cmd=[nsys,'profile','--trace=cuda,nvtx,osrt',
             '--sample=none','--trace-fork-before-exec=true',
             '--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
             '--capture-range-end=repeat','--output',str(prefix),*cmd]
        print(shlex.join(cmd),flush=True)
    os.execvpe(cmd[0],cmd,env)

if __name__=='__main__': main()
