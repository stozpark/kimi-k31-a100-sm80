# SPDX-License-Identifier: Apache-2.0
"""Bounded-score prefill top-k prototype, exact FP32 order and K+1 frontier.

The existing scorer produces one key interval at a time. This is not a
single-kernel score/top-k fusion: it bounds peak score storage, not the
aggregate score writes. Stock remains the repair and reference path.
"""
import torch


def pack_reference(scores, lengths, offset, id_bits):
    """Positive int64 keys: ordered FP32 bits followed by global row-local ID.

    Zero is padding. Normalize signed zero for cutoff equality. Never rank
    NaNs: flag the row for repair instead. No float rounding is introduced.
    """
    raw = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    mag = raw & 0x7FFFFFFF
    nan = mag > 0x7F800000
    raw = torch.where(mag == 0, 0, raw)
    order = raw ^ torch.where((raw & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    pos = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int64)
    live = pos[None, :] < lengths[:, None]
    keys = (order << id_bits) | (pos[None, :] + offset)
    return torch.where(live & ~nan, keys, 0), (live & nan).any(dim=1)


def pack_block(scores, lengths, offset, id_bits):
    if scores.is_cuda:
        from vllm.v1.attention.ops.sm80_prefill_stream_kernels import pack
        return pack(scores, lengths, offset, id_bits)
    return pack_reference(scores, lengths, offset, id_bits)


def checked_top(keys, take):
    """Independent certificate for a distinct-positive-key top-k frontier.

    Values must be original keys. Every positive key at/above the returned
    cutoff must be represented exactly once. Padding zeros need not be unique.
    """
    n = min(take, keys.shape[1])
    values, indices = keys.topk(n, dim=1, largest=True, sorted=True)
    if keys.is_cuda:
        from vllm.v1.attention.ops.sm80_prefill_stream_kernels import certify_keys
        bad = certify_keys(keys, values, indices)
    else:
        positive = values > 0
        want = (keys > 0).sum(dim=1).clamp(max=n)
        cutoff = values[:, -1:]
        ge = ((keys >= cutoff) & (keys > 0)).sum(dim=1)
        bad = ((keys.gather(1, indices) != values).any(dim=1)
               | (positive.sum(dim=1) != want) | (ge != want)
               | ((values[:, :-1] == values[:, 1:]) & positive[:, :-1]).any(dim=1)
               | (values[:, :-1] < values[:, 1:]).any(dim=1))
    if n < take:
        values = torch.nn.functional.pad(values, (0, take-n))
    return values, bad


def stream_topk(score, q, kv, weights, ks, ke, width, k, block, *,
                score_kwargs=None, observer=None):
    """Evaluate all live keys with the existing scorer, at aligned offsets.

    Each segment and each running merge keeps K+1 distinct ordered keys.
    On failure or a true global K/K+1 score tie, mark the row for stock repair.
    The observer sees the actual FP32 block before it is released.
    """
    assert 1 <= width < 2**30 and 0 < k < block and block % 64 == 0
    assert q.shape[0] > 0 and ks.dtype == ke.dtype == torch.int32
    assert ks.shape == ke.shape == (q.shape[0],)
    assert kv[0].shape[0] + width < 2**31
    rows = q.shape[0]
    bits = max(1, (width-1).bit_length())
    take = k+1
    lengths = ke.to(torch.int64) - ks.to(torch.int64)
    invalid = ((ks < 0) | (ke > kv[0].shape[0]) | (lengths < 0) | (lengths > width))
    lengths = torch.where(invalid, 0, lengths).to(torch.int32).contiguous()
    safe_starts = torch.where(invalid, 0, ks).contiguous()
    bad = invalid.clone()
    running = torch.zeros((rows, take), dtype=torch.int64, device=q.device)
    max_live = int(lengths.max().item())
    for offset in range(0, max_live, block):
        span = min(block, width-offset)
        live = (lengths-offset).clamp(0, span).contiguous()
        starts = (safe_starts + offset).contiguous()
        ends = (starts+live).contiguous()
        scores = score(q, kv, weights, starts, ends, span, **(score_kwargs or {}))
        assert scores.shape == (rows, span) and scores.dtype == torch.float32
        if observer is not None:
            observer(scores, offset, live)
        keys, nan = pack_block(scores, live, offset, bits)
        del scores
        frontier, rejected = checked_top(keys, take)
        del keys
        bad |= nan | rejected
        running, rejected = checked_top(torch.cat((running, frontier), dim=1), take)
        bad |= rejected
    bad |= (running.gt(0).sum(dim=1) != lengths.clamp(max=take))
    # Compare only score bits, never the temporary token-ID tie breaker.
    bad |= ((lengths > k) & ((running[:, k-1] >> bits) == (running[:, k] >> bits)))
    chosen = running[:, :k]
    ids = torch.where(chosen > 0, chosen & ((1 << bits)-1), -1).to(torch.int32)
    return ids.contiguous(), bad.contiguous()
