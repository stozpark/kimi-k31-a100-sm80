# SPDX-License-Identifier: Apache-2.0
"""Exact C1 Triton KDA prefill metadata from scheduler CPU lengths.

Never change the varlen kernel's sequence geometry or recurrent arithmetic.
The optional complete Akk store is a separate ablation of zero initialization.
"""
from dataclasses import dataclass

import torch

CHUNK = 64
MODES = ("off", "metadata", "metadata-store")


@dataclass(frozen=True)
class PrefillPlan:
    source_cu: torch.Tensor
    tokens: int
    indices: torch.Tensor
    offsets: torch.Tensor
    complete_store: bool


def host_plan(cu_cpu, tokens):
    """Same integer values/dtypes as prepare_chunk_indices/offsets for C1."""
    if (not cu_cpu.is_cpu or cu_cpu.shape != (2,)
            or cu_cpu.dtype not in (torch.int32, torch.int64)
            or not 0 < tokens < 2**31
            or int(cu_cpu[0]) != 0 or int(cu_cpu[1]) != tokens):
        return None
    nt = (tokens + CHUNK - 1) // CHUNK
    # Stock uses async_tensor_h2d(..., dtype=cu_seqlens.dtype).
    ids = torch.zeros((nt,2), dtype=cu_cpu.dtype, device="cpu")
    ids[:,1] = torch.arange(nt, dtype=cu_cpu.dtype, device="cpu")
    # Stock cumsum of int32 or int64 offsets produces int64.
    offsets = torch.tensor([0,nt], dtype=torch.int64, device="cpu")
    return ids, offsets


def build_plan(mode, cu_cpu, cu, tokens):
    if mode not in MODES:
        raise ValueError("invalid C1 KDA prefill plan mode")
    if mode == "off" or cu_cpu is None or cu is None:
        return None
    if (not cu.is_cuda or cu.shape != (2,) or not cu.is_contiguous()
            or cu.dtype != cu_cpu.dtype):
        return None
    host = host_plan(cu_cpu, tokens)
    if host is None:
        return None
    from vllm.utils.torch_utils import async_tensor_h2d
    ids, offsets = host
    ids = async_tensor_h2d(ids, device=cu.device, dtype=cu.dtype)
    offsets = async_tensor_h2d(offsets, device=cu.device, dtype=torch.int64)
    # The backend allows CPU/device lengths to differ in spec decode. We only
    # construct this plan for pure C1 prefill, but fail closed on any unexpected
    # device discrepancy. A device assertion is fatal to the worker, not a
    # recoverable fallback; it does not perform a normal-path D2H read.
    torch._assert_async((cu[0] == 0) & (cu[1] == tokens),
                        "C1 KDA prefill CPU/device sequence lengths disagree")
    return PrefillPlan(cu, tokens, ids, offsets, mode == "metadata-store")


def unpack_plan(plan, q, cu, lower_bound, chunk_size):
    """Keep the pinned path for unsupported or absent metadata."""
    if plan is None or lower_bound is None:
        return None, None, False
    if (q.ndim != 4 or q.shape[0] != 1 or q.shape[1] != plan.tokens
            or cu is not plan.source_cu or cu.shape != (2,)
            or chunk_size != CHUNK or q.device != cu.device):
        raise RuntimeError("C1 KDA plan reused for incompatible forward")
    nt = (plan.tokens + CHUNK - 1) // CHUNK
    if (plan.indices.shape != (nt,2) or plan.offsets.shape != (2,)
            or plan.indices.dtype != cu.dtype or plan.offsets.dtype != torch.int64
            or not plan.indices.is_contiguous() or not plan.offsets.is_contiguous()
            or plan.indices.device != cu.device or plan.offsets.device != cu.device):
        raise RuntimeError("malformed C1 KDA prefill plan")
    return plan.indices, plan.offsets, plan.complete_store
