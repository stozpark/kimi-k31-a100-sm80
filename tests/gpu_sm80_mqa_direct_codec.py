#!/usr/bin/env python3
"""Strict isolated MQA direct BF16 codec gate; no model or tolerance."""
import argparse
import itertools
import os

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.common import e4m3_uint8_to_f32
from vllm.v1.attention.ops.mqa_logits_triton import (
    _e4m3_to_bf16_exact,
    fp8_paged_mqa_logits_triton as paged,
    fp8_mqa_logits_triton as prefill,
)


@triton.jit
def _compare_codec(Ref, Direct, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    raw = i.to(tl.uint8)
    a = e4m3_uint8_to_f32(raw).to(tl.bfloat16)
    b = _e4m3_to_bf16_exact(raw)
    tl.store(Ref + i, a.to(tl.uint16, bitcast=True))
    tl.store(Direct + i, b.to(tl.uint16, bitcast=True))


def codec():
    a = torch.empty(256, dtype=torch.uint16, device="cuda")
    b = torch.empty_like(a)
    _compare_codec[(1,)](a, b, BLOCK=256, num_warps=4)
    x, y = a.cpu().tolist(), b.cpu().tolist()
    mismatches = [(hex(i), hex(u), hex(v)) for i, (u, v) in
                  enumerate(zip(x, y)) if u != v]
    # Fail closed even on NaN payload/sign differences: no assumption
    # about the SM80 FP32->BF16 cast's hardware NaN policy.
    print(dict(codec_codes=256, mismatches=mismatches), flush=True)
    if mismatches:
        raise AssertionError("direct codec is not bitwise equal to CUDA reference")


def finite(shape):
    raw = torch.randint(0, 254, shape, device="cuda", dtype=torch.int16)
    return (raw + (raw >= 127)).to(torch.uint8).view(torch.float8_e4m3fn)


def same(a, b, label):
    u, v = a.view(torch.int32), b.view(torch.int32)
    if not torch.equal(u, v):
        mismatch = (u != v).nonzero()[0].tolist()
        raise AssertionError(f"{label}: first raw FP32 mismatch at {mismatch}")


def prefill_case(width, rows):
    starts = [0 if i % 2 == 0 else 7 for i in range(rows)]
    ends = [s + max(0, width - (rows - 1 - i) * 13)
            for i, s in enumerate(starts)]
    q = finite((rows, 32, 128))
    k = finite((width+8, 128))
    scale = torch.exp2(torch.randint(-4, 3, (width+8,), device="cuda").float())
    w = torch.randn(rows, 32, device="cuda")
    ks = torch.tensor(starts, dtype=torch.int32, device="cuda")
    ke = torch.tensor(ends, dtype=torch.int32, device="cuda")
    args = (q, (k, scale), w, ks, ke, width)
    a, b = prefill(*args), prefill(*args, direct_bf16=True)
    for i, (s, e) in enumerate(zip(starts, ends)):
        stop = min(width, ((e-s+63)//64)*64)
        same(a[i, :stop], b[i, :stop], "prefill")


def paged_case(width, bsz, next_n, ctx2d, use_indices, offset):
    bs, h, d = 64, 32, 128
    rows = bsz * next_n
    pages = (width+bs-1)//bs + offset//bs + 1
    nb = bsz * pages
    q = finite((bsz, next_n, h, d))
    keys = finite((nb, bs, d))
    scale = torch.exp2(torch.randint(-4, 3, (nb, bs), device="cuda").float())
    cache = torch.empty((nb, bs, d+4), device="cuda", dtype=torch.uint8)
    raw = cache.view(nb, -1)
    raw[:, :bs*d].copy_(keys.view(torch.uint8).reshape(nb, -1))
    raw[:, bs*d:].copy_(scale.view(torch.uint8).reshape(nb, -1))
    table = torch.arange(nb, dtype=torch.int32, device="cuda").reshape(bsz, pages)
    table[:, 1] = -1  # invalid page inside a live interval
    w = torch.randn(rows, h, device="cuda")
    lengths = torch.full((bsz,), width, dtype=torch.int32, device="cuda")
    if ctx2d:
        lengths = lengths[:, None] - torch.arange(next_n-1, -1, -1,
                                                  device="cuda", dtype=torch.int32)[None, :]
    indices = None
    if use_indices:
        indices = torch.arange(rows, device="cuda", dtype=torch.int32) % bsz
        indices[-1] = -1
    start = torch.tensor(offset, device="cuda", dtype=torch.int32) if offset else None
    a = torch.empty((rows, width), device="cuda", dtype=torch.float32)
    z = torch.empty_like(a)
    sentinel = 0x7fc00042

    def run(direct, out):
        return paged(q, cache, w, lengths, table, width, indices,
                     out=out, direct_bf16=direct, context_start=start,
                     force_unpaired=True)

    def reset():
        a.view(torch.int32).fill_(sentinel)
        z.view(torch.int32).fill_(sentinel)

    def check(label):
        # Outputs start with identical raw poison bits. Compare all columns,
        # including invalid pages, invalid requests, and unowned tile tails.
        same(a, z, label)
        active = lengths if ctx2d else (lengths[:, None] -
            torch.arange(next_n-1, -1, -1, device="cuda")[None, :])
        for i, n in enumerate(active.reshape(-1).clamp(0, width).cpu().tolist()):
            stop = min(width, ((n+63)//64)*64)
            assert bool((a[i, stop:].view(torch.int32) == sentinel).all()), "stock tail"
            assert bool((z[i, stop:].view(torch.int32) == sentinel).all()), "direct tail"

    reset()
    run(False, a)
    run(True, z)
    check("paged eager")
    torch.cuda.synchronize()
    g0, g1 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        run(False, a)
    with torch.cuda.graph(g1):
        run(True, z)
    for step in range(3):
        lengths.sub_(31)
        q.view(torch.uint8).copy_(finite(q.shape).view(torch.uint8))
        w.copy_(torch.randn_like(w))
        if indices is not None:
            indices.copy_(indices.flip(0))
        table[:, 0], table[:, 2] = table[:, 2].clone(), table[:, 0].clone()
        reset()
        g0.replay()
        g1.replay()
        check(f"paged replay {step}")

    def time(graph):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*1000/30
    times = [(time(g0), time(g1)), (time(g1), time(g0))]
    print(dict(width=width, batch=bsz, next_n=next_n, ctx2d=ctx2d,
               indices=use_indices, offset=offset, bitwise=True,
               stock_us=[times[0][0], times[1][1]],
               direct_us=[times[0][1], times[1][0]]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths", type=int, nargs="+", default=[257, 4096, 32768])
    a = p.parse_args()
    assert torch.cuda.get_device_capability() == (8, 0)
    if min(a.widths) < 257:
        p.error("width >= 257 required for replay and page fixtures")
    os.environ["KIMI_SM80_MQA_PAIR"] = "0"
    torch.manual_seed(2028)
    with torch.inference_mode():
        codec()
        for width in a.widths:
            for rows in (1, 5, 8):
                prefill_case(width, rows)
            for bsz, next_n in ((1, 1), (1, 5), (2, 3)):
                for ctx2d, indices in itertools.product((False, True), repeat=2):
                    paged_case(width, bsz, next_n, ctx2d, indices, 0)
                    if ctx2d:
                        paged_case(width, bsz, next_n, ctx2d, indices, 64)
    print("PASS_DIRECT_CODEC_AND_LOGITS_BITS; full model qualification pending", flush=True)


if __name__ == "__main__":
    main()
