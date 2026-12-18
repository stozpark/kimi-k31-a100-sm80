# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM80 TP8 exact DSA decode workload partitioning.

KV and projection weights stay replicated. No approximate retrieval, new score
formula, lower precision, local-candidate pruning or sparse MLA change.
"""
import math
import os

import torch


def shard_width(max_len: int, page_size: int, world_size: int) -> int:
    """Uniform contiguous shards aligned to both pages and stock MQA tiles."""
    if min(max_len, page_size, world_size) <= 0:
        raise ValueError("positive max_len, page_size and world_size required")
    alignment = math.lcm(page_size, 64)
    return ((max_len + world_size * alignment - 1)
            // (world_size * alignment)) * alignment


def row_ends(lens: torch.Tensor, batch: int, next_n: int) -> torch.Tensor:
    """Match stock MQA causal lengths (native or one length per request)."""
    if lens.numel() == batch * next_n:
        return lens.reshape(-1).clamp_min(0)
    if lens.numel() != batch:
        raise ValueError("unsupported decode length layout")
    offset = torch.arange(next_n - 1, -1, -1,
                          dtype=lens.dtype, device=lens.device)
    return (lens.reshape(batch, 1) - offset).clamp_min(0).reshape(-1)


def validate_startup(config) -> None:
    """All TP ranks agree before any rank-dependent decode collective."""
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import get_world_group, in_the_same_node_as
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    mode = os.environ.get("KIMI_SM80_TP_INDEXER_SHARD", "off")
    pair = os.environ.get("KIMI_SM80_MQA_PAIR", "0")
    direct = os.environ.get("KIMI_SM80_MQA_DIRECT_BF16", "0")
    audit = os.environ.get("KIMI_SM80_TP_INDEXER_AUDIT", "0")
    prefill = os.environ.get("KIMI_SM80_PREFILL_SHARD", "off")
    prefill_codec = os.environ.get("KIMI_SM80_PREFILL_DIRECT_BF16", "0")
    prefill_reuse = os.environ.get("KIMI_SM80_PREFILL_KEY_REUSE", "0")
    score_block = os.environ.get("KIMI_SM80_PREFILL_SCORE_BLOCK", "0")
    fused_score = os.environ.get("KIMI_SM80_PREFILL_FUSED_SCORE", "0")
    paged_prefill = os.environ.get("KIMI_SM80_PREFILL_PAGED_KV", "off")
    long_context_only = os.environ.get("KIMI_SM80_PREFILL_LONG_CONTEXT_ONLY", "0")
    audit_scope = os.environ.get("KIMI_SM80_PREFILL_AUDIT_SCOPE", "off")
    profile_mode = os.environ.get("KIMI_SM80_PREFILL_WINDOW_PROFILE", "off")
    local_pair = os.environ.get("KIMI_SM80_PREFILL_LOCAL_PAIR", "off")
    dynamic_certificate = os.environ.get("KIMI_SM80_PREFILL_DYNAMIC_CERTIFICATE", "0")
    regression_trace = os.environ.get("KIMI_SM80_PREFILL_REGRESSION_TRACE", "0")
    multi = os.environ.get("KIMI_SM80_MULTI_SEQ_FALLBACK","0")
    selective_image = os.environ.get("KIMI_SM80_IMAGE_SELECTIVE_REPAIR","0")
    limit = config.scheduler_config.max_num_seqs
    tp = get_tp_group()
    # The optional PP transport must agree across stages as well as TP lanes.
    # All SM80 PP workers join, even when their local option is off.
    if config.parallel_config.pipeline_parallel_size > 1:
        world = get_world_group()
        pp_flags = tuple(os.environ.get(k, default) for k,default in (
            ("KIMI_SM80_STATIC_PP","off"), ("KIMI_SM80_STATIC_PP_ROWS","8"),
            ("KIMI_SM80_PP_PACK_SAMPLED","0"), ("KIMI_SM80_PP_FUSED_PACK","0"),
            ("KIMI_SM80_PP_LAYER_PROFILE","off"),
            ("KIMI_SM80_C1_INDEXER_WORKSPACE","0"), ("KIMI_SM80_MEMORY_REPORT","0"),
            ("KIMI_SM80_KDA_PREFILL_PLAN","off"), ("KIMI_SM80_IMAGE_STOCK","0"),
        ))
        pp_flags += (multi, limit, prefill, prefill_reuse, config.cache_config.enable_prefix_caching if multi != "0" else None, selective_image)
        specs = [None]*world.world_size
        dist.all_gather_object(specs, pp_flags, group=world.cpu_group)
        if any(x[0] != "off" or x[4] != "off" or x[5] != "0" or x[6] != "0" or x[7] != "off" or x[8] != "0" or x[9] != "0" or x[-1] != "0" for x in specs) and any(x != specs[0] for x in specs):
            raise RuntimeError("static PP, layer profile or memory configuration differs across world ranks")
    if tp.world_size > 1:
        flags = [None] * tp.world_size
        dist.all_gather_object(flags, (mode, pair, direct, audit, prefill, prefill_codec, prefill_reuse, score_block, fused_score, paged_prefill, long_context_only, audit_scope, profile_mode, dynamic_certificate, regression_trace, local_pair), group=tp.cpu_group)
        if any(x[0] != "off" or x[2] == "1" or x[3] != "0" or x[4] != "off" or x[5] != "0" or x[6] != "0" or x[7] != "0" or x[8] != "0" or x[9] != "off" or x[10] != "0" or x[11] != "off" or x[12] != "off" or x[13] != "0" or x[14] != "0" or x[15] != "off" for x in flags):
            if any(x != flags[0] for x in flags):
                raise RuntimeError("TP indexer mode/pair/codec/audit/prefill differs across TP ranks")
    if audit not in ("0", "1"):
        raise RuntimeError("KIMI_SM80_TP_INDEXER_AUDIT must be 0 or 1")
    if audit == "1":
        from vllm.v1.attention.ops.sm80_indexer_audit import AUDIT_MODES
        if mode not in AUDIT_MODES or not config.model_config.enforce_eager:
            raise RuntimeError("TP indexer audit requires guarded mode and enforce_eager")
    if prefill_codec not in ("0", "1") or (prefill_codec == "1" and prefill == "off"):
        raise RuntimeError("invalid prefill direct BF16 configuration")
    if prefill_reuse not in ("0", "1") or (prefill_reuse == "1" and prefill == "off"):
        raise RuntimeError("invalid prefill key reuse configuration")
    if (score_block not in ("0", "8192", "16384", "32768", "65536", "131072")
            or (score_block != "0" and prefill not in ("shadow-rows", "guarded-rows"))):
        raise RuntimeError("invalid streaming prefill block configuration")
    if (fused_score not in ("0", "1") or (fused_score == "1" and
            (score_block == "0" or prefill_reuse != "0"))):
        raise RuntimeError("invalid fused prefill score configuration")
    if (long_context_only not in ("0", "1") or (long_context_only == "1" and
            (prefill not in ("shadow-rows", "guarded-rows") or prefill_reuse != "1"
             or prefill_codec != "0" or score_block != "0" or fused_score != "0"))):
        raise RuntimeError("long-context policy requires isolated paired row sharding")
    from vllm.v1.attention.ops.sm80_prefill_telemetry import parse_scope
    if parse_scope(audit_scope) is not None and not (prefill.startswith("shadow") or local_pair == "shadow"):
        raise RuntimeError("bounded prefill audit requires shadow mode")
    if profile_mode not in ("off", "shape", "live"):
        raise RuntimeError("invalid prefill window profile mode")
    if dynamic_certificate not in ("0","1") or (dynamic_certificate == "1" and
            (prefill not in ("shadow-rows","guarded-rows") or score_block != "0" or fused_score != "0")):
        raise RuntimeError("invalid dynamic prefill certificate configuration")
    if regression_trace not in ("0","1"):
        raise RuntimeError("invalid prefill regression trace flag")
    if prefill not in ("off", "shadow", "guarded", "shadow-rows", "guarded-rows"):
        raise RuntimeError("invalid KIMI_SM80_PREFILL_SHARD")
    if selective_image not in ("0","1") or (selective_image == "1" and not (
            os.environ.get("KIMI_SM80_IMAGE_STOCK") == "2" and multi in ("0","1")
            and prefill in ("shadow-rows","guarded-rows") and prefill_reuse == "1"
            and mode == paged_prefill == "off")):
        raise RuntimeError("invalid image selective repair profile")
    if multi not in ("0","1","2") or (multi != "0" and not (
            2 <= limit <= 8 and os.environ.get("KIMI_SM80_IMAGE_STOCK") in ("1","2")
            and (multi != "2" or os.environ.get("KIMI_SM80_IMAGE_STOCK") == "2")
            and (prefill == "guarded-rows" or ((multi == "2" or selective_image == "1") and prefill == "shadow-rows"))
            and prefill_reuse == "1"
            and mode == paged_prefill == local_pair == audit_scope == "off"
            and pair == direct == prefill_codec == score_block == dynamic_certificate == long_context_only == "0"
            and os.environ.get("KIMI_SM80_STATIC_PP","off") == "off"
            and os.environ.get("KIMI_SM80_DECODE_SINGLE_PAGE","0") == "0")):
        raise RuntimeError("invalid SM80 multi-sequence fallback configuration")
    pc = config.parallel_config
    kda_plan = os.environ.get("KIMI_SM80_KDA_PREFILL_PLAN","off")
    if kda_plan not in ("off","metadata","metadata-store"):
        raise RuntimeError("invalid KDA prefill plan mode")
    if kda_plan != "off":
        from vllm.v1.worker.sm80_memory import c1_config
        if (not current_platform.is_cuda() or not current_platform.is_device_capability(80)
                or not c1_config(config) or not config.model_config.enforce_eager
                or getattr(config.model_config.hf_config,"model_type",None) != "kimi_k3"
                or config.model_config.hf_text_config.num_hidden_layers != 93
                or prefill != "off" or local_pair != "off" or paged_prefill != "off"
                or os.environ.get("KIMI_SM80_STATIC_PP","off") != "off"
                or os.environ.get("VLLM_ENABLE_STARTUP_PLAN","0") != "0"):
            raise RuntimeError("KDA prefill plan requires isolated eager Kimi C1 TP8 PP3/4")
        if not all(in_the_same_node_as(tp.cpu_group,source_rank=0)):
            raise RuntimeError("KDA prefill plan requires node-local TP8")
    tight = os.environ.get("KIMI_SM80_C1_INDEXER_WORKSPACE", "0")
    memory_report = os.environ.get("KIMI_SM80_MEMORY_REPORT", "0")
    if tight not in ("0","1") or memory_report not in ("0","1"):
        raise RuntimeError("invalid SM80 memory flags")
    if tight == "1" or memory_report == "1":
        from vllm.v1.worker.sm80_memory import c1_config
        if (not current_platform.is_cuda() or not current_platform.is_device_capability(80)
                or not c1_config(config)
                or getattr(config.model_config.hf_config, "model_type", None) != "kimi_k3"
                or config.model_config.hf_text_config.num_hidden_layers != 93
                or os.environ.get("VLLM_ENABLE_STARTUP_PLAN", "0") != "0"):
            raise RuntimeError("SM80 memory experiment requires Kimi K3 C1 TP8 PP3/4 and fresh profiling")
        if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
            raise RuntimeError("SM80 memory experiment requires node-local TP8")
    if regression_trace == "1":
        if (not current_platform.is_cuda() or not current_platform.is_device_capability(80)
                or not config.model_config.enforce_eager or tp.world_size != 8
                or pc.pipeline_parallel_size not in (3,4) or pc.data_parallel_size != 1
                or pc.prefill_context_parallel_size != 1 or pc.decode_context_parallel_size != 1
                or pc.enable_expert_parallel or config.scheduler_config.max_num_seqs != 1
                or prefill.startswith("shadow") or local_pair == "shadow"
                or profile_mode != "off" or paged_prefill != "off"
                or os.environ.get("KIMI_SM80_PP_LAYER_PROFILE","off") != "off"):
            raise RuntimeError("invalid eager C1 prefill regression trace configuration")
        if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
            raise RuntimeError("prefill regression trace requires node-local TP8")
    if profile_mode != "off":
        if (not current_platform.is_cuda() or not current_platform.is_device_capability(80)
                or not config.model_config.enforce_eager or tp.world_size != 8
                or pc.pipeline_parallel_size not in (3,4) or pc.data_parallel_size != 1
                or pc.prefill_context_parallel_size != 1 or pc.decode_context_parallel_size != 1
                or pc.enable_expert_parallel or config.scheduler_config.max_num_seqs != 1
                or paged_prefill != "off"):
            raise RuntimeError("invalid eager dense prefill window profiling configuration")
        if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
            raise RuntimeError("window profiling requires node-local TP8")
    pp_profile = os.environ.get("KIMI_SM80_PP_LAYER_PROFILE", "off")
    if pp_profile != "off":
        from vllm.v1.worker.sm80_pp_layer_profile import parse_config
        parse_config(pp_profile)
        if (not current_platform.is_cuda() or not current_platform.is_device_capability(80)
                or not config.model_config.enforce_eager or tp.world_size != 8
                or pc.pipeline_parallel_size not in (3,4) or pc.data_parallel_size != 1
                or pc.prefill_context_parallel_size != 1 or pc.decode_context_parallel_size != 1
                or pc.enable_expert_parallel or config.scheduler_config.max_num_seqs != 1
                or os.environ.get("KIMI_SM80_STATIC_PP", "off") != "off"
                or profile_mode != "off" or prefill.startswith("shadow")
                or paged_prefill == "shadow" or local_pair == "shadow" or audit == "1"):
            raise RuntimeError("invalid eager PP layer profiling configuration")
        if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
            raise RuntimeError("PP layer profiling requires node-local TP8")
    if paged_prefill not in ("off", "shadow", "guarded") or (
            paged_prefill != "off" and prefill != "off" and (
                prefill != paged_prefill + "-rows" or prefill_reuse != "1"
                or score_block != "0" or prefill_codec != "0" or long_context_only != "0"
                or audit_scope != "off" or dynamic_certificate != "0")):
        raise RuntimeError("invalid paged prefill configuration")
    if local_pair not in ("off","shadow","active") or (local_pair != "off" and
            (prefill != "off" or paged_prefill != "off"
             or os.environ.get("KIMI_SM80_STATIC_PP","off") != "off")):
        raise RuntimeError("invalid rank-local paired prefill configuration")
    if prefill != "off" or paged_prefill != "off" or local_pair != "off":
        if (not current_platform.is_cuda()
                or not current_platform.is_device_capability(80)
                or tp.world_size != 8 or pc.tensor_parallel_size != 8
                or pc.pipeline_parallel_size not in (3, 4)
                or pc.data_parallel_size != 1 or pc.enable_expert_parallel
                or pc.prefill_context_parallel_size != 1
                or pc.decode_context_parallel_size != 1
                or (limit != 1 and multi == "0")
                or ((prefill.startswith("shadow") or paged_prefill == "shadow" or local_pair == "shadow")
                    and not config.model_config.enforce_eager)):
            raise RuntimeError("Prefill sharding requires SM80 C1 or multi-sequence fallback TP8 PP3/4, PCP=DCP=1, no EP; shadow requires eager")
        if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
            raise RuntimeError("Prefill sharding requires node-local TP8")
        init_logger(__name__).info("Experimental SM80 prefill query sharding: %s; paged: %s; local pair: %s", prefill, paged_prefill, local_pair)
    if mode == "off":
        return
    if (mode not in ("rows", "rows-compact", "rows-guarded", "context", "context-merge", "context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset") or pair != "0"
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability(80)
            or tp.world_size != 8
            or pc.tensor_parallel_size != 8
            or pc.pipeline_parallel_size not in (3, 4)
            or pc.data_parallel_size != 1
            or pc.enable_expert_parallel
            or pc.prefill_context_parallel_size != 1
            or pc.decode_context_parallel_size != 1
            or config.scheduler_config.max_num_seqs != 1):
        raise RuntimeError("TP indexer sharding requires SM80 C1 TP8 PP3/4, DCP=PCP=1, no EP/pair")
    if not all(in_the_same_node_as(tp.cpu_group, source_rank=0)):
        raise RuntimeError("TP indexer sharding requires node-local TP8")
    init_logger(__name__).info("Experimental SM80 TP8 indexer mode: %s", mode)


def context_score(q, cache, weights, lens, table, max_len, indices,
                  rank: int, world_size: int):
    """Reuse stock paged scorer on a page-aligned slice of the logical table.

    Return local FP32 scores. Their original column is rank * width + col.
    Unwritten columns past a row's live length remain ignored by stock top-k.
    """
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    page = cache.shape[1]
    width = shard_width(max_len, page, world_size)
    first = rank * (width // page)
    last = first + width // page
    local_table = table[:, first:last].contiguous()
    if local_table.shape[1] == 0:
        # No page-table entry: preserve the stock invalid-page mask.
        local_table = torch.full((table.shape[0], 1), -1,
                                 dtype=table.dtype, device=table.device)
    # Do not clamp to width before deriving causal lengths for native MTP.
    local_lens = (lens - rank * width).contiguous()
    return fp8_paged_mqa_logits_triton(
        q, cache, weights, local_lens, local_table, width, indices)


def balanced_context_score(q, cache, weights, lens, table, max_len, indices,
                           rank: int, world_size: int):
    """Partition actual live context but keep all CUDA graph shapes static."""
    from vllm.v1.attention.ops.sm80_context_balance import balanced_partition
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    batch, next_n = q.shape[:2]
    page = cache.shape[1]
    width = shard_width(max_len, page, world_size)
    ends = row_ends(lens, batch, next_n).clamp(max=max_len).contiguous()
    start, local_ends, local_table = balanced_partition(
        ends, table, width, page, rank, world_size)
    scores = fp8_paged_mqa_logits_triton(
        q, cache, weights, local_ends.reshape(batch, next_n), local_table,
        width, indices)
    return scores, start, local_ends


def balanced_offset_score(q, cache, weights, lens, table, max_len, indices,
                          rank: int, world_size: int):
    """Use original page table directly; only the logical offset is dynamic."""
    from vllm.v1.attention.ops.sm80_context_plan import plan
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    batch, next_n = q.shape[:2]
    page = cache.shape[1]
    width = shard_width(max_len, page, world_size)
    ends, start, local_ends = plan(lens, batch, next_n, max_len, page, rank, world_size)
    scores = fp8_paged_mqa_logits_triton(
        q, cache, weights, local_ends.reshape(batch, next_n), table,
        width, indices, context_start=start)
    return scores, start, local_ends, ends


def join_context_scores(gathered: torch.Tensor, rows: int,
                        world_size: int, max_len: int) -> torch.Tensor:
    """Rank-major equal-size gathered shards -> original row/column order."""
    width = gathered.shape[-1]
    return (gathered.reshape(world_size, rows, width).transpose(0, 1)
            .reshape(rows, world_size * width)[:, :max_len].contiguous())


def owned_row_end(lens, batch: int, next_n: int, row: int):
    """Extract just one effective causal length without allocating all rows."""
    if not 0 <= row < batch * next_n:
        raise ValueError("invalid verification row")
    if lens.numel() == batch * next_n:
        return lens.reshape(-1)[row:row+1].clamp_min(0)
    if lens.numel() != batch:
        raise ValueError("unsupported decode length layout")
    req, token = divmod(row, next_n)
    return (lens.reshape(-1)[req:req+1] - (next_n - 1 - token)).clamp_min(0)


def score_row(q, cache, weights, lens, table, max_len, indices, row: int,
              *, out=None, end=None, direct_bf16=False):
    """Score a whole row with stock tile arithmetic, optionally in place."""
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    batch, next_n, heads, dim = q.shape
    one_q = q.reshape(batch * next_n, heads, dim)[row:row+1].unsqueeze(0)
    if end is None:
        end = owned_row_end(lens, batch, next_n, row)
    one_lens = end.reshape(1, 1)
    if indices is None:
        req = row // next_n
        one_table = table[req:req+1]
        one_index = None
    else:
        one_table = table
        one_index = indices.reshape(-1)[row:row+1].contiguous()
    return fp8_paged_mqa_logits_triton(
        one_q, cache, weights[row:row+1], one_lens.contiguous(),
        one_table, max_len, one_index, out=out, direct_bf16=direct_bf16)


def sharded_topk(mode, q, cache, weights, lens, table, max_len, indices,
                 out, topk_backend, max_seq_len, tp, *, guard_status=None,
                 audit_layer=None, _observer=None):
    """Write the exact full-row stock top-k result into the existing buffer.

    Returns False for shapes outside the explicitly supported contract.
    Callers must additionally exclude mixed/prefill/padded/DCP/PCP paths.
    No host read of GPU sequence lengths. Dispatch is shape/static-mode based
    so a captured graph can replay as context grows.
    """
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.logger import init_logger

    if q.ndim != 4 or q.shape[2:] != (32, 128):
        return False
    batch, next_n = q.shape[:2]
    rows = batch * next_n
    k = out.shape[1]
    if (mode not in ("rows", "rows-compact", "rows-guarded", "context", "context-merge", "context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset")
            or tp.world_size != 8 or not 1 <= rows <= 8
            or k != 2048 or out.shape[0] != rows
            or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows, 32)
            or lens.numel() not in (batch, rows)
            or lens.dtype != torch.int32
            or not ((lens.ndim == 1 and lens.shape == (batch,))
                    or (lens.ndim == 2 and lens.shape == (batch, next_n)))
            or (indices is not None and indices.numel() != rows)
            # Avoid the separate per-row radix padding contract until verified.
            or topk_backend not in ("auto", "persistent")
            or not out.is_contiguous() or out.dtype != torch.int32
            or os.environ.get("KIMI_SM80_MQA_PAIR", "0") != "0"):
        return False
    if mode in ("rows", "rows-compact", "rows-guarded") and rows == 1:
        return False
    if (mode in ("context-merge", "context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset")
            and shard_width(max_len, cache.shape[1], tp.world_size) < k):
        return False
    if _observer is None and os.environ.get("KIMI_SM80_TP_INDEXER_AUDIT", "0") == "1":
        from vllm.v1.attention.ops.sm80_indexer_audit import shadow_topk
        return shadow_topk(mode, q, cache, weights, lens, table, max_len, indices,
                           out, topk_backend, max_seq_len, tp, layer_name=audit_layer,
                           guard_status=guard_status)
    rank = tp.rank_in_group
    topk = get_indexer_topk(topk_backend)
    if mode == "rows-guarded":
        # A unique-boundary certificate is required to replace independent
        # rank-local stock selections. Ambiguous ties or malformed IDs trigger
        # the original scorer + selector on every TP rank for the whole call.
        # In the common case the fallback receives zero device lengths; its
        # launches are still captured but it does not scan any keys.
        from vllm.v1.attention.ops.sm80_indexer_guard import certify_and_pack
        from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

        matrix = torch.empty((rows, max_len), dtype=torch.float32, device=q.device)
        if rank < rows:
            end = owned_row_end(lens, batch, next_n, rank)
            scores = score_row(q, cache, weights, lens, table, max_len, indices,
                               rank, out=matrix[rank:rank+1], end=end,
                               direct_bf16=os.environ.get(
                                   "KIMI_SM80_MQA_DIRECT_BF16", "0") == "1")
            if _observer is not None:
                _observer.record(scores, 0, end, first_row=rank)
            ids = torch.empty((1, k), dtype=torch.int32, device=q.device)
            topk(scores, end, 1, ids, k, max_seq_len)
            packet = certify_and_pack(scores, ids, end, max_seq_len)
        else:
            packet = torch.full((1, k+4), -1, dtype=torch.int32, device=q.device)
        gathered = tp.all_gather(packet, dim=0)[:rows]
        use_stock = (gathered[:, k] != 0).any()
        if guard_status is not None:
            guard_status.copy_(use_stock)
        # Keep exactly the original lens layout and selector geometry when
        # falling back. For a 1D all-zero length vector the causal subtraction
        # in both stock kernels clamps every row to zero.
        fallback_lens = torch.where(use_stock, lens, 0)
        fp8_paged_mqa_logits_triton(q, cache, weights, fallback_lens, table,
                                   max_len, indices, out=matrix)
        fallback = torch.empty((rows, k), dtype=torch.int32, device=q.device)
        topk(matrix, fallback_lens, next_n, fallback, k, max_seq_len)
        if os.environ.get("KIMI_SM80_DIRECT_SELECT") == "1":
            torch.where(use_stock, fallback, gathered[:, :k], out=out)
        else:
            out.copy_(torch.where(use_stock, fallback, gathered[:, :k]))
    elif mode in ("context-merge", "context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset"):
        # Correctness-first prototype. Never change the model's FP32 scores
        # or the stock selection operator when the true cutoff is ambiguous.
        # All TP ranks must hold replicated indexer Q/K/weights/metadata;
        # this cannot be established by a synthetic component test alone.
        if mode in ("context-merge-fused", "context-merge-balanced", "context-merge-balanced-offset"):
            from vllm.v1.attention.ops import sm80_context_merge_fused as merge
        else:
            from vllm.v1.attention.ops import sm80_context_merge as merge
        from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

        width = shard_width(max_len, cache.shape[1], tp.world_size)
        if width < k:
            return False
        balanced = mode == "context-merge-balanced"
        offset = mode == "context-merge-balanced-offset"
        if offset:
            local, start, local_ends, ends = balanced_offset_score(
                q, cache, weights, lens, table, max_len, indices, rank, tp.world_size)
        else:
            ends = row_ends(lens, batch, next_n).clamp(max=max_len).contiguous()
        if balanced:
            from vllm.v1.attention.ops import sm80_context_balance as balance
            local, start, local_ends = balanced_context_score(
                q, cache, weights, lens, table, max_len, indices,
                rank, tp.world_size)
        elif not offset:
            start = rank * width
            local_ends = (ends - start).clamp(0, width).contiguous()
            local = context_score(q, cache, weights, lens, table, max_len,
                                  indices, rank, tp.world_size)
        if _observer is not None:
            _observer.record(local, start, local_ends)
        local_ids = torch.full((rows, k), -1, dtype=torch.int32, device=q.device)
        # Native persistent selector with a per-row effective local length.
        # Never read unwritten padded score columns as live candidates.
        topk(local, local_ends, 1, local_ids, k, width)
        if offset:
            packet = merge.pack_indices(local, ends, start, local_ids, local_ends=local_ends)
        elif balanced:
            packet = balance.globalize_packet(
                merge.pack_indices(local, local_ends, 0, local_ids), start)
        else:
            packet = merge.pack_indices(local, ends, start, local_ids)
        packets = tp.all_gather(packet, dim=0)
        selected, pivot, bad = merge.merge_packets(packets, ends, tp.world_size, k)
        if offset:
            counts = merge.local_certificate(
                local, ends, start, pivot, selected, bad, local_ends=local_ends)
        elif balanced:
            counts = balance.restore_global_ends(merge.local_certificate(
                local, local_ends, 0, pivot, balance.localize_selected(selected, start), bad), ends)
        else:
            counts = merge.local_certificate(local, ends, start, pivot, selected, bad)
        counts = tp.all_gather(counts, dim=0)
        use_stock = merge.needs_stock(counts, ends, tp.world_size, k, bad)
        if guard_status is not None:
            guard_status.copy_(use_stock)

        # Graph-safe device fallback. Capture both paths, but the original
        # scorer sees zero live lengths on a certified call. It retains the
        # original rank-local selection semantics on a rejected certificate.
        fallback_lens = torch.where(use_stock, lens, 0)
        full = fp8_paged_mqa_logits_triton(
            q, cache, weights, fallback_lens, table, max_len, indices)
        fallback = torch.full_like(out, -1)
        topk(full, fallback_lens, next_n, fallback, k, max_seq_len)
        if os.environ.get("KIMI_SM80_DIRECT_SELECT") == "1":
            # Fresh independent sources; identical int32 shape. Keep the same
            # scalar device predicate, including on CUDA graph replay.
            torch.where(use_stock, fallback, selected, out=out)
        else:
            out.copy_(torch.where(use_stock, fallback, selected))
    elif mode == "context":
        local = context_score(q, cache, weights, lens, table, max_len,
                              indices, rank, tp.world_size)
        full = join_context_scores(tp.all_gather(local, dim=0),
                                   rows, tp.world_size, max_len)
        # Preserve full score shape, original backend/row count, max length,
        # causal metadata, global token IDs, and original tie implementation.
        topk(full, lens, next_n, out, k, max_seq_len)
    else:
        # Each owner evaluates a complete query. There is no local-candidate
        # truncation or merge. Non-owners participate only in the all-gather.
        if rank >= rows:
            owned = torch.full((1, k), -1, dtype=torch.int32, device=q.device)
        else:
            end = owned_row_end(lens, batch, next_n, rank)
            if mode == "rows-compact":
                # One real row, no dummy rows or copy. The upstream persistent
                # top-k launcher chooses a different CTA/smem geometry for 1
                # row than for 5 rows. This is exact selection, but separate
                # parity/latency qualification is required.
                scores = score_row(q, cache, weights, lens, table, max_len,
                                   indices, rank, end=end)
                owned = torch.empty((1, k), dtype=torch.int32, device=q.device)
                topk(scores, end, 1, owned, k, max_seq_len)
            else:
                # Preserve the previous full-row top-k launch geometry, but
                # write the stock MQA result directly into the owned row.
                # Zero lengths make all unowned, uninitialized score rows safe.
                scores = torch.empty((rows, max_len), dtype=torch.float32,
                                     device=q.device)
                score_row(q, cache, weights, lens, table, max_len, indices,
                          rank, out=scores[rank:rank+1], end=end)
                lengths = torch.zeros(rows, dtype=torch.int32, device=q.device)
                lengths[rank:rank+1].copy_(end)
                ids = torch.empty((rows, k), dtype=torch.int32, device=q.device)
                topk(scores, lengths, 1, ids, k, max_seq_len)
                owned = ids[rank:rank+1]
        out.copy_(tp.all_gather(owned, dim=0)[:rows])
    init_logger(__name__).info_once(
        "SM80 TP8 sharded DSA decode active: mode=%s, rows=%d, context_cap=%d",
        mode, rows, max_len)
    return True
