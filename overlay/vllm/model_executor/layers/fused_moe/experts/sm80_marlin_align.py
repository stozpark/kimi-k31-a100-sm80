# SPDX-License-Identifier: Apache-2.0
"""Small TP-only Marlin route alignment, proportional to active routes.

Sort the (expert, route) key, find segment boundaries, and write padded
route IDs/experts directly. No expert-sized histogram, host synchronization
or second fill kernel. Retain stock alignment for larger batches and EP.
"""
import os
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _align(Ids, Sorted, Experts, Total, C: tl.constexpr, E: tl.constexpr,
           B: tl.constexpr, R: tl.constexpr, CAP: tl.constexpr):
    i = tl.arange(0, R)
    raw = tl.load(Ids + i, i < C, other=-1)
    valid = (i < C) & (raw >= 0) & (raw < E)
    ids = tl.where(valid, raw, 0).to(tl.int32)
    # Unique keys sort stably by expert and then original route ID.
    key = tl.where(valid, ids * R + i, E * R + i)
    key = tl.sort(key, descending=False)
    expert = key // R
    route = key % R
    active = expert < E
    prev = tl.gather(expert, tl.maximum(i - 1, 0), 0)
    nxt = tl.gather(expert, tl.minimum(i + 1, R - 1), 0)
    first = (i == 0) | (expert != prev)
    last = (i == R - 1) | (expert != nxt)
    start = tl.associative_scan(tl.where(first, i, 0), 0, _maximum)
    count = i - start + 1
    pad = tl.where(active & last, (B - count % B) % B, 0)
    # Only preceding groups' padding contributes to a valid route offset.
    dst = i + tl.cumsum(pad, 0) - pad
    total = tl.sum(active.to(tl.int32), 0) + tl.sum(pad, 0)
    tl.store(Total, total)
    tl.store(Sorted + dst, route, active)
    # Every nonempty group starts on a block boundary. Larger groups can
    # produce more than one block; store the expert for each block start.
    tl.store(Experts + dst // B, expert, active & (dst % B == 0))
    # Write each group's own padding, then the unused tail. These stores
    # are disjoint from all route stores and from one another.
    p = tl.arange(0, B)
    tl.store(Sorted + dst[:, None] + 1 + p[None, :], C,
             (active & last)[:, None] & (p[None, :] < pad[:, None]))
    tail = tl.arange(0, CAP)
    tl.store(Sorted + tail, C, (tail >= total) & (tail < C * B))
    tl.store(Experts + i, -1, (i >= total // B) & (i < C))


def try_align(topk_ids, block_size, num_experts, expert_map):
    if not (expert_map is None and block_size == 8 and topk_ids.ndim == 2
            and 1 <= topk_ids.shape[0] <= 8 and 1 <= topk_ids.shape[1] <= 16
            and topk_ids.dtype in (torch.int32, torch.int64)
            and topk_ids.is_cuda and topk_ids.is_contiguous()
            and torch.cuda.get_device_capability(topk_ids.device) == (8, 0)
            and topk_ids.numel() < num_experts <= 65536):
        return None
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT:
        return None
    logger.info_once("SM80 active-route-only Marlin alignment selected")
    c = topk_ids.numel()
    r = triton.next_power_of_2(c)
    warps = int(os.environ.get("KIMI_SM80_ALIGN_WARPS", "4")) if c <= 64 else 4
    if warps not in (1, 2, 4):
        raise ValueError("invalid SM80 alignment warp count")
    sorted_ids = torch.empty(c * block_size, dtype=torch.int32,
                             device=topk_ids.device)
    experts = torch.empty(c, dtype=torch.int32, device=topk_ids.device)
    total = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    _align[(1,)](topk_ids, sorted_ids, experts, total, c, num_experts,
                 block_size, r, triton.next_power_of_2(c * block_size),
                 num_warps=warps)
    return sorted_ids, experts, total
