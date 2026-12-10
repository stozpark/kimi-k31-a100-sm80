# SPDX-License-Identifier: Apache-2.0
"""Experimental exact FP32 context candidate merge; no score quantization."""
import torch


def live_mask(scores, ends, start):
    cols = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int32)
    return cols[None, :] < (ends[:, None] - start)


def pack_indices(scores, ends, start, indices):
    """Pack native local IDs and the original FP32 score bits, not scores from a selector."""
    assert scores.dtype == torch.float32 and ends.dtype == torch.int32
    width, k = scores.shape[1], indices.shape[1]
    local_ends = (ends - start).clamp(0, width)
    # Every live ID is needed for a short local shard, including -inf scores.
    natural = torch.arange(k, device=scores.device, dtype=torch.int32)[None, :]
    idx = torch.where((local_ends <= k)[:, None], natural, indices.to(torch.int32))
    valid = (idx >= 0) & (idx < local_ends[:, None])
    vals = scores.gather(1, idx.clamp(0, width-1).to(torch.int64))
    vals = torch.where(valid, vals, float('-inf'))
    ids = torch.where(valid, idx + start, -1)
    return torch.stack((ids, vals.contiguous().view(torch.int32)), dim=-1)


def local_packet(scores, ends, start, k):
    """Reference local selector for CPU tests. Runtime uses native persistent top-k."""
    valid = live_mask(scores, ends, start)
    masked = scores.masked_fill(~valid, float('-inf'))
    take = min(k, scores.shape[1])
    idx = masked.topk(take, dim=1, sorted=False).indices
    if take < k:
        idx = torch.nn.functional.pad(idx, (0, k-take), value=-1)
    return pack_indices(scores, ends, start, idx)


def merge_packets(gathered, ends, world, k):
    """Select from gathered candidates, without defining a new boundary tie rule."""
    rows = ends.numel()
    pairs = gathered.reshape(world, rows, k, 2).transpose(0, 1).reshape(rows, world*k, 2)
    ids = pairs[..., 0].contiguous()
    vals = pairs[..., 1].contiguous().view(torch.float32)
    valid = (ids >= 0) & (ids < ends[:, None])
    vals = vals.masked_fill(~valid, float('-inf'))
    # Identical gathered packets + identical row lengths must give every TP
    # rank exactly the same candidates, even when the tentative cutoff ties.
    # A stable sort over fixed rank-major slots is deterministic; the global
    # certificate below never accepts an ambiguous real cutoff.
    idx = torch.argsort(vals, dim=1, descending=True, stable=True)[:, :k]
    selected = ids.gather(1, idx)
    pivot = vals.gather(1, idx).amin(dim=1)
    ordered = selected.sort(dim=1).values
    malformed = ((selected < 0) | (selected >= ends[:, None])).any(dim=1)
    duplicate = (ordered[:, 1:] == ordered[:, :-1]).any(dim=1)
    bad = malformed | duplicate | torch.isnan(pivot)
    # Short rows have a unique complete set, regardless of score ordering.
    all_ids = torch.arange(k, dtype=torch.int32, device=ends.device)[None, :]
    short_ids = torch.where(all_ids < ends[:, None], all_ids, -1)
    return torch.where((ends <= k)[:, None], short_ids, ordered), pivot, bad


def local_certificate(scores, ends, start, pivot, selected, bad=None):
    """Count ALL live scores at/above cutoff and independently check selected IDs.

    The aligned int32 packet also carries cutoff bits, lengths and error flags.
    No CPU reads or data-dependent shapes; CUDA graph qualification is required.
    """
    valid = live_mask(scores, ends, start)
    ge = (valid & (scores >= pivot[:, None])).sum(dim=1, dtype=torch.int32)
    nan = (valid & torch.isnan(scores)).sum(dim=1, dtype=torch.int32)
    offsets = selected - start
    owned = (offsets >= 0) & (offsets < scores.shape[1]) & (selected < ends[:, None])
    actual = scores.gather(1, offsets.clamp(0, scores.shape[1]-1).to(torch.int64))
    selected_ge = (owned & (actual >= pivot[:, None])).sum(dim=1, dtype=torch.int32)
    zero = torch.zeros_like(ge)
    flag = zero if bad is None else bad.to(torch.int32)
    return torch.stack((ge, nan, selected_ge, pivot.contiguous().view(torch.int32),
                        ends, flag, zero, zero), dim=1)


def needs_stock(gathered_counts, ends, world, k, bad):
    counts = gathered_counts.reshape(world, ends.numel(), 8)
    total = counts[..., :3].sum(dim=0, dtype=torch.int32)
    agree_pivot = (counts[..., 3] == counts[0:1, :, 3]).all(dim=0)
    agree_ends = (counts[..., 4] == counts[0:1, :, 4]).all(dim=0)
    any_bad = (counts[..., 5] != 0).any(dim=0) | bad
    return ((~agree_ends) | (total[:, 1] != 0) |
            ((ends > k) & (~agree_pivot | any_bad | (total[:, 0] != k) |
                            (total[:, 2] != k)))).any()
