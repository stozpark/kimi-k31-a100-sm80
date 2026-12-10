# SPDX-License-Identifier: Apache-2.0
"""SM80 graph-safe certificate for a unique exact top-k selection.

A certificate is accepted iff the selected IDs are distinct and in range,
and exactly K live scores are >= their minimum. That proves the selected
set is the unique exact top-k, including if there are ties inside the set.
Ambiguous boundaries, NaNs and invalid selections force the original
rank-local stock path. No approximate score comparisons or host reads.
"""
import torch

from vllm.triton_utils import tl, triton

_BLOCK = 4096


@triton.jit
def _selected_threshold(Score, Ids, End, Threshold, Invalid,
                        LIMIT: tl.constexpr, K: tl.constexpr):
    n = tl.minimum(tl.maximum(tl.load(End), 0), LIMIT)
    i = tl.arange(0, K)
    ids = tl.load(Ids + i)
    valid = (ids >= 0) & (ids < n)
    v = tl.load(Score + ids, mask=valid & (n > K), other=0.0)
    cutoff = tl.min(tl.where(valid, v, float("inf")), 0)
    ordered = tl.sort(ids, descending=False)
    prev = tl.gather(ordered, tl.maximum(i - 1, 0), 0)
    duplicate = (i > 0) & (ordered >= 0) & (ordered == prev)
    malformed = (ids < -1) | (ids >= n) | (valid & (v != v))
    bad = ((tl.sum(valid.to(tl.int32), 0) != tl.minimum(n, K))
           | (tl.sum(duplicate.to(tl.int32), 0) != 0)
           | (tl.sum(malformed.to(tl.int32), 0) != 0))
    tl.store(Threshold, cutoff)
    tl.store(Invalid, bad.to(tl.int32))


@triton.jit
def _count_at_cutoff(Score, End, Threshold, Counts,
                     LIMIT: tl.constexpr, K: tl.constexpr,
                     BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    n = tl.minimum(tl.maximum(tl.load(End), 0), LIMIT)
    if n > K and tile * BLOCK < n:
        i = tile * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        v = tl.load(Score + i, valid, other=0.0)
        pivot = tl.load(Threshold)
        # A NaN in any live score invalidates the certificate.
        ge = tl.sum((valid & (v >= pivot)).to(tl.int32), 0)
        nan = tl.sum((valid & (v != v)).to(tl.int32), 0)
        tl.store(Counts + tile * 2, ge)
        tl.store(Counts + tile * 2 + 1, nan)
    else:
        tl.store(Counts + tile * 2, 0)
        tl.store(Counts + tile * 2 + 1, 0)


@triton.jit
def _pack(Ids, End, Invalid, Counts, Packet,
          LIMIT: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
          TILES_POW2: tl.constexpr, PAD: tl.constexpr):
    n = tl.minimum(tl.maximum(tl.load(End), 0), LIMIT)
    i = tl.arange(0, TILES_POW2)
    ge = tl.sum(tl.load(Counts + i * 2, i < TILES, other=0), 0)
    nan = tl.sum(tl.load(Counts + i * 2 + 1, i < TILES, other=0), 0)
    bad = (tl.load(Invalid) != 0) | ((n > K) & ((ge != K) | (nan != 0)))
    ids = tl.arange(0, K)
    tl.store(Packet + ids, tl.load(Ids + ids))
    pad = tl.arange(0, PAD)
    tl.store(Packet + K + pad, tl.where(pad == 0, bad.to(tl.int32), 0))


def certify_and_pack(scores, ids, end, max_seq_len):
    """Return [1,K+4] int32: K IDs, fallback flag, three padding words.

    The 16-byte aligned payload shares the existing TP all-gather. Static
    launch sizes depend only on the configured capacity; the current length
    and fallback decision remain entirely on the GPU.
    """
    assert scores.ndim == ids.ndim == 2 and scores.shape[0] == ids.shape[0] == 1
    assert scores.is_contiguous() and ids.is_contiguous() and end.numel() == 1
    assert scores.dtype == torch.float32 and ids.dtype == end.dtype == torch.int32
    k = ids.shape[1]
    assert k == 2048
    limit = max(0, min(scores.shape[1], int(max_seq_len)))
    tiles = max(1, triton.cdiv(limit, _BLOCK))
    threshold = torch.empty(1, dtype=torch.float32, device=scores.device)
    invalid = torch.empty(1, dtype=torch.int32, device=scores.device)
    counts = torch.empty((tiles, 2), dtype=torch.int32, device=scores.device)
    packet = torch.empty((1, k + 4), dtype=torch.int32, device=scores.device)
    _selected_threshold[(1,)](scores, ids, end, threshold, invalid,
                              LIMIT=limit, K=k, num_warps=4)
    _count_at_cutoff[(tiles,)](scores, end, threshold, counts,
                               LIMIT=limit, K=k, BLOCK=_BLOCK, num_warps=4)
    _pack[(1,)](ids, end, invalid, counts, packet, LIMIT=limit, K=k,
                TILES=tiles, TILES_POW2=triton.next_power_of_2(tiles),
                PAD=4, num_warps=4)
    return packet
