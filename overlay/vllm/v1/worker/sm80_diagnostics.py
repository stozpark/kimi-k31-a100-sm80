# SPDX-License-Identifier: Apache-2.0
"""Bounded eager-only observations. Never modify live activations."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path

import torch

_current = ContextVar("sm80_diagnostic", default=None)


def sample(kind, value, ids=False):
    session = _current.get()
    if session is None or session.layer is None or not isinstance(value, torch.Tensor):
        return
    if not value.ndim or not value.shape[0]:
        return
    # Clone before shared scratch or in-place residual writes can reuse storage.
    x = value.detach()
    if x.shape[0] > 8:
        x = torch.cat((x[:1], x[-1:]), dim=0)
    session.values.append((session.layer, kind, ids, x.contiguous().clone()))


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def fingerprints(values):
    out = []
    for layer, name, ids, x in values:
        cpu = x.cpu()
        entry = dict(layer=layer, name=name, shape=list(cpu.shape),
                     dtype=str(cpu.dtype), bits=digest(cpu))
        if ids:
            entry["multiset"] = digest(cpu.sort(dim=-1).values)
        out.append(entry)
    return out


def kernel_totals(events):
    totals = defaultdict(float)
    for e in events:
        if e.device_type == torch.autograd.DeviceType.CUDA:
            totals[e.name] += e.time_range.elapsed_us() / 1000
    return dict(sorted(totals.items(), key=lambda kv: -kv[1]))


class Diagnostics:
    def __init__(self, directory, stage, rank, kernels):
        root = Path(directory)
        self.path = root / f"stage{stage}-tp{rank}.jsonl"
        self.path.touch(exist_ok=False)
        self.layer = None
        self.request = 0
        self.counts = defaultdict(int)
        self.profile = kernels and rank == 0
        self.done = set()
        self.record = None

    def select(self, scheduler, shape, config):
        if scheduler.scheduled_new_reqs:
            self.request += 1
            self.counts.clear()
        if not shape or not self.request:
            return False
        phase = shape["phase"]
        if not config["low"] <= shape["context_after"] <= config["high"]:
            return False
        i = self.counts[phase]
        self.counts[phase] += 1
        return i % config["every"] == 0 and i // config["every"] < config["limit"]

    @contextmanager
    def capture(self, shape):
        self.values = []
        self.layer = None
        self.record = None
        phase = shape["phase"]
        probe = os.environ.get("KIMI_SM80_TOPK_PROBE")
        trial = ""
        if probe:
            try:
                trial = (Path(probe) / "active").read_text().strip()
            except FileNotFoundError:
                pass
        profile = self.profile and phase not in self.done
        ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) if profile else nullcontext()
        token = _current.set(self)
        try:
            with ctx as prof:
                yield
            if self.record is None:
                raise RuntimeError("missing layer timing record")
            if self.values:
                torch.cuda.synchronize(self.values[0][-1].device)
            self.record.update(request=self.request, trial=trial, trace=fingerprints(self.values))
            if profile:
                self.done.add(phase)
                self.record["kernels_ms"] = kernel_totals(prof.events())
            with self.path.open("a") as f:
                f.write(json.dumps(self.record) + "\n")
        finally:
            self.values.clear()
            self.layer = None
            _current.reset(token)
