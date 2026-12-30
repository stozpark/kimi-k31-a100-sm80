"""Compare the actual Ling EP8 alignment kernel with a CPU oracle or native GPU layout."""

import os
import sys
import runpy
import tempfile
from pathlib import Path
import torch
import triton

p = (
    Path(sys.argv[1])
    / "vllm/model_executor/layers/fused_moe/experts/ling_sm80_align.py"
)
gpu = "--gpu" in sys.argv
interp = os.getenv("TRITON_INTERPRET") == "1"
device = "cuda" if gpu else "cpu"
if gpu:
    assert not interp and torch.cuda.get_device_capability() == (8, 0)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )


def oracle(ids, mapping):
    groups = {}
    for i, e in enumerate(ids.flatten().tolist()):
        if 0 <= e < 512 and 0 <= mapping[e] < 64:
            groups.setdefault(mapping[e], []).append(i)
    return sorted(
        (e, t)
        for e, group in groups.items()
        for t in group + [ids.numel()] * (-len(group) % 8)
    )


def run(m):
    torch.manual_seed(41)
    eligible = m["eligible"]
    ep = torch.arange(512, dtype=torch.int32, device=device)
    ids = torch.zeros(1, 8, device=device, dtype=torch.int32)
    assert eligible(ids, ep, 64, 512, 8)
    for x, em, e, g, b in [
        (ids, None, 64, 512, 8),
        (ids, ep, 512, 512, 8),
        (ids, ep, 64, 512, 16),
        (ids.float(), ep, 64, 512, 8),
        (ids, ep.long(), 64, 512, 8),
        (ids.expand(9, -1).contiguous(), ep, 64, 512, 8),
        (ids[:, :4], ep, 64, 512, 8),
    ]:
        assert not eligible(x, em, e, g, b)
    if not (gpu or interp):
        from triton.backends.compiler import GPUTarget

        fn = m["_align"]
        for n in range(1, 9):
            c = n * 8
            r = triton.next_power_of_2(c)
            for dtype in ("i32", "i64"):
                sig = dict(
                    zip(
                        fn.arg_names,
                        ["*" + dtype] + ["*i32"] * 4 + ["constexpr"] * 5,
                        strict=True,
                    )
                )
                src = triton.compiler.ASTSource(
                    fn, signature=sig, constexprs=dict(C=c, E=512, B=8, R=r, CAP=r * 8)
                )
                obj = triton.compile(
                    src,
                    target=GPUTarget("cuda", 80, 32),
                    options={"num_warps": 1 if c <= 32 else 2},
                )
                assert obj.asm["cubin"] and ".target sm_80" in obj.asm["ptx"]
        print("PASS 16 SM80 alignment builds and 7 fallback guards")
        return
    tests = 0
    for n in range(1, 9):
        for j in range(8):
            rank = (n + j) % 8
            entries = ep // 8 if j % 2 else ep % 64
            mapping = torch.where((ep % 8 if j % 2 else ep // 64) == rank, entries, -1)
            local = torch.where(mapping >= 0)[0].int()
            ids = torch.randint(512, (n, 8), device=device, dtype=torch.int32)
            if j == 1:
                ids.fill_(local[0].item())
            if j == 2:
                ids[:] = local[:8]
            if j == 3:
                ids.fill_(int(torch.where(mapping < 0)[0][0]))
            if j == 4:
                ids[:] = local[: n * 8].reshape(n, 8)
            if j == 5:
                ids[:, ::2] = local[3]
            if j == 6:
                ids[:, ::2] = -1
            if j == 7:
                ids[:, ::2] = 512
            if j % 2:
                ids = ids.long()
            layout = m["align"](ids, mapping)
            got = m["canonical"](layout, ids.numel())
            assert got == oracle(ids, mapping.tolist()), (n, j)
            end = int(layout[2].item())
            assert (layout[0][end:] == ids.numel()).all() and (
                layout[1][end // 8 :] == -1
            ).all()
            if gpu and j < 6:
                stock = moe_align_block_size(
                    ids, 8, 512, mapping, ignore_invalid_experts=True
                )
                assert m["canonical"](stock, ids.numel()) == got
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = m["align"](ids, mapping)
                ids.copy_(local[:8].expand(n, 8))
                graph.replay()
                assert m["canonical"](replay, ids.numel()) == oracle(
                    ids, mapping.tolist()
                )
            tests += 1
    print(
        "PASS",
        tests,
        "EP8 layouts: linear/round-robin, duplicates, empty, invalid and padding",
    )


with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "route.py"
    f.write_text(
        p.read_text().replace(
            "from vllm.triton_utils import tl, triton",
            "import triton, triton.language as tl",
        )
    )
    run(runpy.run_path(str(f)))
