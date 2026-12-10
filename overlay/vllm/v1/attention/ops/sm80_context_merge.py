# SPDX-License-Identifier: Apache-2.0
"""Experimental exact FP32 context candidate merge; no score quantization."""
import torch


def live_mask(scores, ends, start):
    cols = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int32)
    return cols[None, :] < (ends[:, None] - start)


def local_packet(scores, ends, start, k):
    """[rows,k,2] int32 packet: global ID and untouched FP32 score bits."""
    assert scores.dtype == torch.float32 and ends.dtype == torch.int32
    valid = live_mask(scores, ends, start)
    masked = scores.masked_fill(~valid, float('-inf'))
    take = min(k, scores.shape[1])
    idx = masked.topk(take, dim=1, sorted=False).indices
    ok = valid.gather(1, idx)
    vals = masked.gather(1, idx)
    ids = torch.where(ok, idx.to(torch.int32) + start, -1)
    if take < k:
        ids = torch.nn.functional.pad(ids, (0, k-take), value=-1)
        vals = torch.nn.functional.pad(vals, (0, k-take), value=float('-inf'))
    return torch.stack((ids, vals.contiguous().view(torch.int32)), dim=-1)


def merge_packets(gathered, ends, world, k):
    """Select from gathered candidates, without defining a new boundary tie rule."""
    rows = ends.numel()
    pairs = gathered.reshape(world, rows, k, 2).transpose(0, 1).reshape(rows, world*k, 2)
    ids = pairs[..., 0].contiguous()
    vals = pairs[..., 1].contiguous().view(torch.float32)
    valid = (ids >= 0) & (ids < ends[:, None])
    vals = vals.masked_fill(~valid, float('-inf'))
    idx = vals.topk(k, dim=1, sorted=False).indices
    selected = ids.gather(1, idx)
    pivot = vals.gather(1, idx).amin(dim=1)
    ordered = selected.sort(dim=1).values
    malformed = ((selected < 0) | (selected >= ends[:, None])).any(dim=1)
    duplicate = (ordered[:, 1:] == ordered[:, :-1]).any(dim=1)
    bad = malformed | duplicate | torch.isnan(pivot)
    # A short row needs every live index, even if some scores are -inf.
    all_ids = torch.arange(k, dtype=torch.int32, device=ends.device)[None, :]
    short_ids = torch.where(all_ids < ends[:, None], all_ids, -1)
    return torch.where((ends <= k)[:, None], short_ids, selected), pivot, bad


def local_certificate(scores, ends, start, pivot, selected):
    """Count ALL live scores at/above the selected cutoff, not just candidates."""
    valid = live_mask(scores, ends, start)
    ge = (valid & (scores >= pivot[:, None])).sum(dim=1, dtype=torch.int32)
    nan = (valid & torch.isnan(scores)).sum(dim=1, dtype=torch.int32)
    # Independently read selected scores on the owning shard. Do not trust
    # a candidate packet to associate the correct score with its token ID.
    offsets = selected - start
    owned = (offsets >= 0) & (offsets < scores.shape[1]) & (selected < ends[:, None])
    actual = scores.gather(1, offsets.clamp(0, scores.shape[1]-1).to(torch.int64))
    selected_ge = (owned & (actual >= pivot[:, None])).sum(dim=1, dtype=torch.int32)
    return torch.stack((ge, nan, selected_ge), dim=1)


def needs_stock(gathered_counts, ends, world, k, bad):
    counts = gathered_counts.reshape(world, ends.numel(), 3).sum(dim=0, dtype=torch.int32)
    return ((ends > k) & (bad | (counts[:, 0] != k) | (counts[:, 1] != 0) | (counts[:, 2] != k))).any()
