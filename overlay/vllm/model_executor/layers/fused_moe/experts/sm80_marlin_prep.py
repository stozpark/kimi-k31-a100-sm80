# SPDX-License-Identifier: Apache-2.0
"""Experimental CTA-level launch fusion of stock input QDQ and small-route alignment.

The branches write disjoint buffers and require no inter-CTA synchronization.
The next Marlin GEMM runs on the same stream after both have completed.
No change to weights, quantization, scale groups, routes or reduction.
"""
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.fused_moe.experts.sm80_marlin_align import _align
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_quant_triton_kernel,
)

logger = init_logger(__name__)

# Reuse the actual stock QDQ implementation, not a second approximation.
_qdq = _mxfp8_quant_triton_kernel()


@triton.jit
def _prepare(X, Q, Ids, Sorted, Experts, Total,
             M: tl.constexpr, K: tl.constexpr,
             C: tl.constexpr, E: tl.constexpr,
             R: tl.constexpr, CAP: tl.constexpr,
             Q_TILES: tl.constexpr):
    if tl.program_id(1) < Q_TILES:
        # Exactly the stock 4x512, 2-warp QDQ grid and arguments.
        _qdq(X, Q, X, M, K, K, 1, K, 1, 0, 0,
             BLOCK_M=4, BLOCK_K=512, FP8_MAX=448.0,
             TINY=1.1754943508222875e-38,
             DEQUANT=True, EMULATE_FP8=True, DIRECT_ROUND=False)
    elif tl.program_id(0) == 0:
        # Only one extra CTA writes the entire alignment metadata.
        # The same route algebra as try_align, with two instead of four warps.
        _align(Ids, Sorted, Experts, Total, C, E, 8, R, CAP)


def try_prepare(x, topk_ids, num_experts, global_num_experts, expert_map):
    """None means caller must execute the unchanged QDQ/alignment paths."""
    from vllm import envs

    if (envs.VLLM_BATCH_INVARIANT
            or os.getenv("KIMI_SM80_MARLIN_ALIGN", "0") != "1"
            or os.getenv("KIMI_SM80_QDQ_INPUT", "stock") != "stock"
            or os.getenv("KIMI_SM80_QDQ_ROUND", "stock") != "stock"):
        return None
    if not (expert_map is None and global_num_experts in (-1, num_experts)
            and x.ndim == topk_ids.ndim == 2
            and 1 <= x.shape[0] == topk_ids.shape[0] <= 8
            and 1 <= topk_ids.shape[1] <= 16
            and 0 < x.shape[1] and x.shape[1] % 32 == 0
            and x.dtype == torch.bfloat16
            and topk_ids.dtype in (torch.int32, torch.int64)
            and x.is_contiguous() and topk_ids.is_contiguous()
            and x.is_cuda and topk_ids.device == x.device
            and torch.cuda.get_device_capability(x.device) == (8, 0)
            and topk_ids.numel() < num_experts <= 65536):
        return None
    m, k = x.shape
    c = topk_ids.numel()
    r = triton.next_power_of_2(c)
    cap = triton.next_power_of_2(c * 8)
    q = torch.empty_like(x)
    sorted_ids = torch.empty(c * 8, dtype=torch.int32, device=x.device)
    experts = torch.empty(c, dtype=torch.int32, device=x.device)
    total = torch.empty(1, dtype=torch.int32, device=x.device)
    q_tiles = triton.cdiv(k, 512)
    _prepare[(triton.cdiv(m, 4), q_tiles + 1)](
        x, q, topk_ids, sorted_ids, experts, total, m, k, c, num_experts,
        r, cap, q_tiles, num_warps=2)
    logger.info_once("SM80 combined Marlin input QDQ and route alignment selected.")
    return q, (sorted_ids, experts, total)
