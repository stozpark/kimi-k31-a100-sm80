# SPDX-License-Identifier: Apache-2.0
"""Graph-safe live-length partition for replicated SM80 DSA indexer caches."""
import math

import torch


def balanced_partition(ends, table, width, page, rank, world):
    """Static buffer width, dynamic page/tile-aligned shard span and offset.

    ends: effective global causal lengths, already clamped to context cap.
    width: static per-rank capacity, aligned to lcm(page, 64).
    Returns device scalar start, local effective lengths and local page table.
    Never moves actual lengths or page IDs to the host.
    """
    alignment = math.lcm(page, 64)
    assert 0 <= rank < world and width > 0 and width % alignment == 0
    assert ends.ndim == 1 and ends.dtype == table.dtype == torch.int32
    assert table.ndim == 2 and ends.numel() > 0 and table.device == ends.device
    span = ((ends.amax().clamp(0, world * width) + world * alignment - 1)
            // (world * alignment)) * alignment
    start = span * rank
    local_ends = (ends - start).clamp_min(0).minimum(span).contiguous()
    if table.shape[1] == 0:
        return start, local_ends, torch.full((table.shape[0], 1), -1,
                                             device=table.device, dtype=table.dtype)
    cols = torch.arange(width // page, device=table.device, dtype=torch.int64)
    global_cols = cols + start // page
    valid = (cols < span // page) & (global_cols < table.shape[1])
    local_table = table.index_select(1, global_cols.clamp(0, table.shape[1]-1))
    local_table = torch.where(valid[None, :], local_table, -1).contiguous()
    return start, local_ends, local_table


def globalize_packet(packet, start):
    """Translate live local IDs only; preserve padding and FP32 score bits."""
    ids = packet[..., 0]
    ids.copy_(torch.where(ids >= 0, ids + start, -1))
    return packet


def localize_selected(selected, start):
    """Translate global IDs for a local certificate; negatives stay invalid."""
    return (selected - start).contiguous()


def restore_global_ends(counts, ends):
    """Consensus compares global causal lengths, not different local lengths."""
    counts[:, 4].copy_(ends)
    return counts
