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
    from vllm.distributed.parallel_state import in_the_same_node_as
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    mode = os.environ.get("KIMI_SM80_TP_INDEXER_SHARD", "off")
    pair = os.environ.get("KIMI_SM80_MQA_PAIR", "0")
    tp = get_tp_group()
    if tp.world_size > 1:
        flags = [None] * tp.world_size
        dist.all_gather_object(flags, (mode, pair), group=tp.cpu_group)
        if any(x[0] != "off" for x in flags):
            if any(x != flags[0] for x in flags):
                raise RuntimeError("TP indexer mode/pair differs across TP ranks")
    if mode == "off":
        return
    pc = config.parallel_config
    if (mode not in ("rows", "context") or pair != "0"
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


def join_context_scores(gathered: torch.Tensor, rows: int,
                        world_size: int, max_len: int) -> torch.Tensor:
    """Rank-major equal-size gathered shards -> original row/column order."""
    width = gathered.shape[-1]
    return (gathered.reshape(world_size, rows, width).transpose(0, 1)
            .reshape(rows, world_size * width)[:, :max_len].contiguous())


def score_row(q, cache, weights, lens, table, max_len, indices, row: int):
    """Score one complete original row with identical stock tile arithmetic."""
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    batch, next_n, heads, dim = q.shape
    one_q = q.reshape(batch * next_n, heads, dim)[row:row+1].unsqueeze(0)
    one_lens = row_ends(lens, batch, next_n)[row:row+1].reshape(1, 1)
    if indices is None:
        req = row // next_n
        one_table = table[req:req+1]
        one_index = None
    else:
        one_table = table
        one_index = indices.reshape(-1)[row:row+1].contiguous()
    return fp8_paged_mqa_logits_triton(
        one_q, cache, weights[row:row+1], one_lens.contiguous(),
        one_table, max_len, one_index)


def sharded_topk(mode, q, cache, weights, lens, table, max_len, indices,
                 out, topk_backend, max_seq_len, tp):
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
    if (mode not in ("rows", "context")
            or tp.world_size != 8 or not 1 <= rows <= 8
            or k != 2048 or out.shape[0] != rows
            or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows, 32)
            or lens.numel() not in (batch, rows)
            or lens.dtype != torch.int32
            or (indices is not None and indices.numel() != rows)
            or topk_backend not in ("auto", "persistent", "per_row")
            or os.environ.get("KIMI_SM80_MQA_PAIR", "0") != "0"):
        return False
    if mode == "rows" and rows == 1:
        return False
    rank = tp.rank_in_group
    topk = get_indexer_topk(topk_backend)
    if mode == "context":
        local = context_score(q, cache, weights, lens, table, max_len,
                              indices, rank, tp.world_size)
        full = join_context_scores(tp.all_gather(local, dim=0),
                                   rows, tp.world_size, max_len)
        # Preserve full score shape, original backend/row count, max length,
        # causal metadata, global token IDs, and original tie implementation.
        topk(full, lens, next_n, out, k, max_seq_len)
    else:
        # Each active rank owns a complete query row. No local-candidate merge.
        # Preserve stock top-k's *full row count*, as persistent_topk changes
        # CTA grouping at 4/8 rows. Set unowned lengths to zero; no score read
        # is permitted for these rows. Gather only the owner's original IDs.
        owned = torch.full((1, k), -1, dtype=torch.int32, device=q.device)
        if rank < rows:
            scores = torch.empty((rows, max_len), dtype=torch.float32,
                                 device=q.device)
            scores[rank:rank+1].copy_(score_row(
                q, cache, weights, lens, table, max_len, indices, rank))
            lengths = torch.zeros(rows, dtype=torch.int32, device=q.device)
            lengths[rank:rank+1].copy_(row_ends(lens, batch, next_n)[rank:rank+1])
            ids = torch.full((rows, k), -1, dtype=torch.int32, device=q.device)
            topk(scores, lengths, 1, ids, k, max_seq_len)
            owned.copy_(ids[rank:rank+1])
        out.copy_(tp.all_gather(owned, dim=0)[:rows])
    init_logger(__name__).info_once(
        "SM80 TP8 sharded DSA decode active: mode=%s, rows=%d, context_cap=%d",
        mode, rows, max_len)
    return True
