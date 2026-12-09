# SPDX-License-Identifier: Apache-2.0
"""Experimental SM80 MXFP4 weight-only BF16 Tensor Core MoE for M<=8.

Use the existing Marlin packing and BF16/SiTU/QDQ boundaries. Group matching
local expert routes into 16-row MMA tiles; split K to expose more CTAs on
small decode batches. No full dequantization or second model weight copy.
"""
import math
import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton, tldevice
from vllm.v1.attention.ops.common import (
    e4m3_uint8_to_f32, f32_to_e4m3_uint8,
)
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import (
    _local_expert, _weight_bf16, _situ, _qdq32,
)

logger = init_logger(__name__)


@triton.jit
def _group_routes(Ids, Map, Experts, Rows,
                  E: tl.constexpr, GE: tl.constexpr, C: tl.constexpr,
                  BC: tl.constexpr, BM: tl.constexpr, HAS_MAP: tl.constexpr):
    anchor = tl.program_id(0)
    rr = tl.arange(0, BC)
    gid = tl.load(Ids + rr, rr < C, other=-1).to(tl.int64)
    if HAS_MAP:
        local = tl.load(Map + gid, (gid >= 0) & (gid < GE), other=-1).to(tl.int64)
    else:
        local = gid
    expert, valid = _local_expert(Ids, Map, anchor, E, GE, HAS_MAP)
    match = (rr < C) & (local == expert) & valid
    prior = tl.sum((match & (rr < anchor)).to(tl.int32), 0)
    # One anchor for each 16 matching routes, including duplicate IDs/maps.
    if valid & (prior % BM == 0):
        pos = tl.cumsum(match.to(tl.int32), 0) - 1 - prior
        lane = tl.arange(0, BM)
        chosen = tl.min(tl.where(match[None, :] & (pos[None, :] == lane[:, None]),
                                 rr[None, :], C), 1)
        tl.store(Rows + anchor * BM + lane, tl.where(chosen < C, chosen, -1))
        tl.store(Experts + anchor, expert.to(tl.int32))
    else:
        tl.store(Experts + anchor, -1)


@triton.jit
def _group(Ids, Map, Experts, Rows, anchor,
           M: tl.constexpr, E: tl.constexpr, GE: tl.constexpr,
           BM: tl.constexpr, HAS_MAP: tl.constexpr):
    lane = tl.arange(0, BM)
    if M == 1:
        # No metadata launch for ordinary single-token decode.
        e, valid = _local_expert(Ids, Map, anchor, E, GE, HAS_MAP)
        rr = tl.where(lane == 0, anchor, -1)
    else:
        e = tl.load(Experts + anchor).to(tl.int64)
        valid = (e >= 0) & (e < E)
        rr = tl.load(Rows + anchor * BM + lane, valid, other=-1)
    return e, valid, rr


@triton.jit
def _qdq_rows(z, BM: tl.constexpr, BN: tl.constexpr):
    x = tl.reshape(z, (BM, BN // 32, 32))
    a = tl.maximum(tl.max(tl.abs(x), 2), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(a / 448.)) + 127., 0.), 254.)
    q = f32_to_e4m3_uint8(x * tl.exp2(127. - sb[:, :, None]))
    b = sb.to(tl.int32)
    s = tl.where(b > 0, b << 23, 1 << 22).to(tl.float32, bitcast=True)
    return tl.reshape(e4m3_uint8_to_f32(q) * s[:, :, None], (BM, BN))


@triton.jit
def _split_bounds(split, K: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr):
    # Balanced contiguous K-tile ranges, without entirely masked splits.
    TILES: tl.constexpr = (K + BK - 1) // BK
    BASE: tl.constexpr = TILES // SK
    REM: tl.constexpr = TILES % SK
    start = split * BASE + tl.minimum(split, REM)
    end = start + BASE + (split < REM).to(tl.int32)
    return start, end


@triton.jit
def _w13_mma(X, W, S, Ids, Map, Experts, Rows, Act, Partial,
             M: tl.constexpr, R: tl.constexpr, E: tl.constexpr, GE: tl.constexpr,
             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr,
             BETA: tl.constexpr, LINEAR: tl.constexpr,
             HAS_MAP: tl.constexpr, QDQ: tl.constexpr):
    anchor = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    e, valid, rr = _group(Ids, Map, Experts, Rows, anchor, M, E, GE, BM, HAS_MAP)
    if valid:
        safe = tl.maximum(rr, 0)
        gate = tl.full((BM, BN), 0., tl.float32)
        up = tl.full((BM, BN), 0., tl.float32)
        start, end = _split_bounds(split, K, BK, SK)
        for step in range(start, end):
            k = step * BK + tl.arange(0, BK)
            x = tl.load(X + (safe[:, None] // R) * K + k[None, :],
                        (rr[:, None] >= 0) & (k[None, :] < K), other=0.).to(tl.bfloat16)
            # Dequantization uses the existing pinned Marlin inverse layout.
            # tl.dot receives actual BF16 tiles, not FP32 elementwise products.
            wg = tl.trans(_weight_bf16(W, S, e, n, k, 2 * N, K, valid))
            wu = tl.trans(_weight_bf16(W, S, e, n + N, k, 2 * N, K, valid))
            gate = tl.dot(x, wg, gate)
            up = tl.dot(x, wu, up)
        mask = (rr[:, None] >= 0) & (n[None, :] < N)
        if SK == 1:
            z = _situ(gate, up, BETA, LINEAR)
            if QDQ:
                z = _qdq_rows(z, BM, BN)
            tl.store(Act + safe[:, None] * N + n[None, :], z, mask)
        else:
            ptr = Partial + (split * M * R + safe[:, None]) * 2 * N
            tl.store(ptr + n[None, :], gate, mask)
            tl.store(ptr + N + n[None, :], up, mask)


@triton.jit
def _w13_merge(Partial, Ids, Map, Act, M: tl.constexpr, R: tl.constexpr,
               E: tl.constexpr, GE: tl.constexpr, N: tl.constexpr,
               BN: tl.constexpr, SK: tl.constexpr, BETA: tl.constexpr,
               LINEAR: tl.constexpr, HAS_MAP: tl.constexpr, QDQ: tl.constexpr):
    row = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    _, valid = _local_expert(Ids, Map, row, E, GE, HAS_MAP)
    if valid:
        s = tl.arange(0, SK)
        ptr = Partial + (s[:, None] * M * R + row) * 2 * N + n[None, :]
        g = tl.sum(tl.load(ptr, n[None, :] < N, other=0.), 0)
        u = tl.sum(tl.load(ptr + N, n[None, :] < N, other=0.), 0)
        z = _situ(g, u, BETA, LINEAR)
        if QDQ:
            z = _qdq32(z, BN)
        tl.store(Act + row * N + n, z, n < N)


@triton.jit
def _w2_mma(Act, W, S, Ids, Map, Experts, Rows, Router, Partial,
            M: tl.constexpr, R: tl.constexpr, E: tl.constexpr, GE: tl.constexpr,
            K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr,
            HAS_MAP: tl.constexpr):
    anchor = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    e, valid, rr = _group(Ids, Map, Experts, Rows, anchor, M, E, GE, BM, HAS_MAP)
    if valid:
        safe = tl.maximum(rr, 0)
        acc = tl.full((BM, BN), 0., tl.float32)
        start, end = _split_bounds(split, N, BK, SK)
        for step in range(start, end):
            k = step * BK + tl.arange(0, BK)
            a = tl.load(Act + safe[:, None] * N + k[None, :],
                        (rr[:, None] >= 0) & (k[None, :] < N), other=0.).to(tl.bfloat16)
            w = tl.trans(_weight_bf16(W, S, e, n, k, K, N, valid))
            acc = tl.dot(a, w, acc)
        if SK == 1:
            # Fused BF16 router epilogue: halve route-output traffic when
            # there is no split-K FP32 accumulation to preserve.
            score = tl.load(Router + safe, rr >= 0, other=0.).to(tl.bfloat16).to(tl.float32)
            z = acc.to(tl.bfloat16).to(tl.float32)
            acc = (z * score[:, None]).to(tl.bfloat16).to(tl.float32)
        tl.store(Partial + (split * M * R + safe[:, None]) * K + n[None, :],
                 acc, (rr[:, None] >= 0) & (n[None, :] < K))


@triton.jit
def _w2_merge(Partial, Ids, Map, Router, Out, M: tl.constexpr, R: tl.constexpr,
              E: tl.constexpr, GE: tl.constexpr, K: tl.constexpr,
              SK: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr,
              HAS_MAP: tl.constexpr):
    m = tl.program_id(0)
    route = tl.arange(0, BR)
    row = m * R + route
    gid = tl.load(Ids + row, route < R, other=-1).to(tl.int64)
    if HAS_MAP:
        e = tl.load(Map + gid, (gid >= 0) & (gid < GE), other=-1).to(tl.int64)
    else:
        e = gid
    valid = (route < R) & (e >= 0) & (e < E)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    # Accumulate all split-K tiles before the stock BF16 output boundary.
    acc = tl.full((BR, BN), 0., tl.float32)
    for split in tl.static_range(SK):
        v = tl.load(Partial + (split * M * R + row[:, None]) * K + n[None, :],
                    valid[:, None] & (n[None, :] < K), other=0.)
        acc += v
    if SK == 1:
        weighted = acc
    else:
        z = acc.to(tl.bfloat16).to(tl.float32)
        score = tl.load(Router + row, valid, other=0.).to(tl.bfloat16).to(tl.float32)
        weighted = (z * score[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + m * K + n, tl.sum(weighted, 0), n < K)


def try_mma_mxfp4(x, w1, w2, s1, s2, ids, router, expert_map, output,
                  beta, linear_beta, qdq, *, config=None, audit=None):
    """Return False before writes on unsupported shapes; no silent error fallback.

    config=(tile_n, tile_k, split_w13, split_w2, warps).
    audit is for explicit eager test runs; records compiled PTX for MMA proof.
    """
    if not (current_platform.is_cuda() and current_platform.is_device_capability(80)):
        return False
    if x.ndim != 2 or ids.ndim != 2 or w1.ndim != 3 or w2.ndim != 3 or output.shape != x.shape:
        return False
    m, k = x.shape
    e, n, r = w1.shape[0], w2.shape[1] * 16, ids.shape[1]
    if not (1 <= m <= 8 and 1 <= r <= 32 and e > 0 and
            64 <= k <= 8192 and 64 <= n <= 4096 and k % 64 == n % 64 == 0 and
            beta is not None and math.isfinite(beta) and beta > 0 and
            (linear_beta is None or math.isfinite(linear_beta)) and
            w1.shape == (e, k//16, 4*n) and w2.shape == (e, n//16, 2*k) and
            s1.shape == (e, k//32, 2*n) and s2.shape == (e, n//32, k) and
            ids.shape == router.shape == (m, r) and
            ids.dtype in (torch.int32, torch.int64) and router.dtype == torch.float32 and
            x.dtype == output.dtype == torch.bfloat16 and w1.dtype == w2.dtype == torch.int32 and
            s1.dtype == s2.dtype == torch.float8_e8m0fnu and
            all(t.is_cuda and t.device == x.device and t.is_contiguous()
                for t in (x, w1, w2, s1, s2, ids, router, output))):
        return False
    if expert_map is not None and not (
            expert_map.ndim == 1 and expert_map.is_contiguous() and
            expert_map.device == x.device and expert_map.dtype in (torch.int32, torch.int64)):
        return False

    bn, bk, sk1, sk2, warps = config if config is not None else (
        int(os.environ.get("KIMI_SM80_MMA_N", "32")),
        int(os.environ.get("KIMI_SM80_MMA_K", "64")),
        int(os.environ.get("KIMI_SM80_MMA_SPLIT_W13", "2")),
        int(os.environ.get("KIMI_SM80_MMA_SPLIT_W2", "2")),
        int(os.environ.get("KIMI_SM80_MMA_WARPS", "4")),
    )
    if bn not in (32, 64) or bk not in (32, 64, 128) or sk1 not in (1, 2, 4, 8) or sk2 not in (1, 2, 4, 8) or warps not in (4, 8):
        raise ValueError("invalid SM80 MMA tile/split configuration")
    if n % bn or k % bn or sk1 > triton.cdiv(k, bk) or sk2 > triton.cdiv(n, bk):
        return False
    c, bm = m*r, 16
    # Bound additional graph-pool workspace for the candidate, not model KV.
    scratch_bytes = 2*c*n + (2 if sk2 == 1 else 4)*c*k*sk2 + (8*c*n*sk1 if sk1 > 1 else 0) + 4*c*(bm+1)
    if scratch_bytes > 64 * 2**20:
        return False
    ge = e if expert_map is None else expert_map.numel()
    emap = ids if expert_map is None else expert_map
    has_map = expert_map is not None
    experts = torch.empty((c,), device=x.device, dtype=torch.int32) if m > 1 else ids
    rows = torch.empty((c, bm), device=x.device, dtype=torch.int32) if m > 1 else ids
    act = torch.empty((c, n), device=x.device, dtype=x.dtype)
    partial1 = torch.empty((sk1, c, 2*n), device=x.device, dtype=torch.float32) if sk1 > 1 else act
    partial2 = torch.empty((sk2, c, k), device=x.device,
                           dtype=x.dtype if sk2 == 1 else torch.float32)
    if m > 1:
        _group_routes[(c,)](ids, emap, experts, rows, e, ge, c,
                            triton.next_power_of_2(c), bm, has_map, num_warps=4)
    g1 = _w13_mma[(c, n//bn, sk1)](
        x, w1, s1.view(torch.uint8), ids, emap, experts, rows, act, partial1,
        m, r, e, ge, k, n, bm, bn, bk, sk1, float(beta),
        float(linear_beta or 0.), has_map, qdq, num_warps=warps, num_stages=2)
    if sk1 > 1:
        _w13_merge[(c, n//bn)](partial1, ids, emap, act, m, r, e, ge, n,
                              bn, sk1, float(beta), float(linear_beta or 0.),
                              has_map, qdq, num_warps=4)
    g2 = _w2_mma[(c, k//bn, sk2)](
        act, w2, s2.view(torch.uint8), ids, emap, experts, rows, router, partial2,
        m, r, e, ge, k, n, bm, bn, bk, sk2, has_map,
        num_warps=warps, num_stages=2)
    _w2_merge[(m, triton.cdiv(k, 64))](
        partial2, ids, emap, router, output, m, r, e, ge, k, sk2,
        triton.next_power_of_2(r), 64, has_map, num_warps=4)
    if audit is not None:
        audit["w13_ptx"] = g1.asm.get("ptx", "")
        audit["w2_ptx"] = g2.asm.get("ptx", "")
    logger.info_once("SM80 grouped MXFP4 BF16 Tensor Core MoE selected: M=%d K=%d N=%d E=%d R=%d QDQ=%s config=%s", m, k, n, e, r, qdq, (bn,bk,sk1,sk2,warps))
    return True
