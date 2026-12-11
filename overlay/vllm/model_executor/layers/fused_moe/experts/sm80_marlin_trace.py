# SPDX-License-Identifier: Apache-2.0
"""Opt-in host NVTX scopes for eager SM80 Marlin diagnostics.

Resolve once per worker import. Off creates no NVTX events and does not
query CUDA. Even off, the Python context-manager overhead is nonzero.
Never use instrumented timings as production speed measurements.
"""
import os
from contextlib import contextmanager, nullcontext

_DISABLED = nullcontext()


def _disabled(name):
    return _DISABLED


@contextmanager
def _enabled(name):
    from torch.cuda import nvtx
    nvtx.range_push("SM80_MARLIN/" + name)
    try:
        yield
    finally:
        nvtx.range_pop()


trace_range = _enabled if os.environ.get("KIMI_SM80_MARLIN_TRACE") == "1" else _disabled
