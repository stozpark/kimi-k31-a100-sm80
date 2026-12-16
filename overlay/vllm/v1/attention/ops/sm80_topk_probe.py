# SPDX-License-Identifier: Apache-2.0
"""Opt-in C1 prefill diagnostic. Never invoked by decode graph replay."""
import hashlib
import json
import os
from pathlib import Path
import re

import torch


def canonicalize_(ids):
    """Keep every padding slot and duplicate. Bound scratch even on long prompts."""
    if ids.dtype != torch.int32 or ids.ndim != 2:
        raise ValueError("expected a 2D int32 top-k view")
    for block in ids.split(128):
        valid = block >= 0
        ordered = block.masked_fill(~valid, torch.iinfo(torch.int32).max).sort(1).values
        positions = valid.cumsum(1).sub_(1).clamp_min_(0)
        block.copy_(torch.where(valid, ordered.gather(1, positions), block))


def fingerprint(row):
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


_last = None


class Trial:
    def __init__(self, root, spec, tp):
        # Only the leader reads the shared mount. Never branch into a TP
        # collective on independently read files. Empty during warmup.
        self.root = Path(root)
        self.spec = int(spec)
        control = self.root / "active"
        value = None
        if tp.rank_in_group == 0:
            try:
                value = control.read_text().strip()
            except FileNotFoundError:
                value = ""
            except OSError:
                value = "error"
        value = tp.broadcast_object(value, src=0)
        self.active = bool(value)
        self.sharded = False
        self.stock = False
        self.sample_row = -1
        if not value:
            self.mode = "C" if self.spec else "F"
            return
        if not re.fullmatch(r"[a-f0-9]{32} [A-F]", value):
            raise RuntimeError("invalid top-k probe control")
        self.token, self.mode = value.split()
        if (self.mode == "F") != (self.spec == 0):
            raise RuntimeError("F requires spec=0, A-E require spec=4")

    @property
    def sort(self):
        return self.mode in "DEF"

    @property
    def shard(self):
        return "off" if self.mode in "AD" else "guarded-rows"

    @property
    def reuse(self):
        return self.mode in "CEF"

    def finish(self, ids, layer, width):
        global _last
        # Only acknowledge a real native or guarded window; small-window
        # stock fallbacks do not count as proof of sharding.
        sample = (self.active and _last != self.token and width >= 4096
                  and ids.size(0) and (self.sharded if self.shard != "off" else self.stock))
        if sample:
            before = ids[self.sample_row].clone()
        if self.sort:
            canonicalize_(ids)
        if sample:
            import torch.distributed as dist
            rank = dist.get_rank()
            row = ids[self.sample_row]
            if self.sort:
                expected = before.clone()
                valid = before >= 0
                expected[valid] = before[valid].sort().values
                if not torch.equal(expected, row):
                    raise RuntimeError("sampled canonical ordering mismatch")
            record = dict(mode=self.mode, spec=self.spec, rank=rank, layer=str(layer),
                          width=int(width), row=self.sample_row, rows=ids.size(0), shard=self.sharded,
                          reuse=self.reuse, ordered=fingerprint(before),
                          multiset=fingerprint(before.sort().values),
                          published=fingerprint(row))
            path = self.root / f"{self.token}.{rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
            _last = self.token
