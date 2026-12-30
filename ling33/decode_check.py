"""Ling CSA fused decode selector: offline compilation, CPU interpreter or A100 replay."""

import ast
import os
from pathlib import Path
import runpy
import sys
import tempfile

import torch
import triton


def extract(path, names):
    source = path.read_text()
    funcs = {
        f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)
    }
    lines = source.splitlines()
    return "".join(
        "\n".join(lines[(f.decorator_list or [f])[0].lineno - 1 : f.end_lineno]) + "\n"
        for f in map(funcs.get, names.split())
    )


def verify(m, gpu):
    device = "cuda" if gpu else "cpu"
    torch.manual_seed(907)
    if gpu:
        assert torch.cuda.get_device_capability() == (8, 0)
    for width in [512, 513, 2048, 8192, 65536, 262144]:
        limit = width * 4
        lengths = [
            0,
            1,
            2047,
            2048,
            2049,
            2050,
            2051,
            2052,
            2053,
            2054,
            2055,
            4095,
            4096,
            4099,
            4100,
            limit - 3,
            limit - 2,
            limit - 1,
            limit,
            limit,
        ]
        lengths = torch.tensor([min(i, limit) for i in lengths], device=device)
        logical = lengths - 1
        valid = lengths > 0
        valid[-1] = False
        scores = torch.randint(-4, 5, (len(lengths), width), device=device).float()
        scores[-2].zero_()
        scores[-2, ::2] = -0.0
        scores[-3] = torch.randn(width, device=device)
        scores[-4].fill_(-float("inf"))
        scores[-5].fill_(1)
        scores[-5, -16:] = float("inf")
        # Poison causally invisible blocks, as in the score kernel's early exit.
        scores.masked_fill_(
            torch.arange(width, device=device) >= lengths[:, None] // 4, float("nan")
        )
        buf = torch.full(
            (len(lengths) + 2, 2176), -17, dtype=torch.int32, device=device
        )

        def launch():
            m["select_decode_indices"](scores, logical, valid, buf[1:-1], 4, 2048)

        def check():
            ref = m["csa_select_tokens"](
                scores, torch.where(valid, logical + 1, 0), 4, 2048
            )
            torch.testing.assert_close(buf[1:-1, :2051], ref, atol=0, rtol=0)
            assert (buf[:, 2051:] == -17).all() and (buf[[0, -1]] == -17).all()

        launch()
        check()
        if gpu:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                launch()
            for _ in range(3):
                buf.fill_(-17)
                scores.normal_()
                logical.copy_(logical.roll(1))
                valid.copy_(valid.roll(1))
                g.replay()
                check()
        print("PASS", width, "blocks", len(lengths), "rows", flush=True)


def main():
    ops = Path(sys.argv[1]) / "vllm/models/bailing_v3/nvidia/ops"
    code = "import torch,triton,triton.language as tl\n"
    code += extract(
        ops / "csa_decode.py",
        "_csa_order_key _emit_csa_row _select_decode_indices select_decode_indices",
    )
    code += extract(ops / "csa.py", "csa_dense_indices csa_select_tokens")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "selector.py"
        f.write_text(code)
        m = runpy.run_path(str(f))
        gpu = "--gpu" in sys.argv
        interp = os.getenv("TRITON_INTERPRET") == "1"
        assert not (gpu and interp)
        if gpu or interp:
            verify(m, gpu)
            return
        from triton.backends.compiler import GPUTarget

        fn = m["_select_decode_indices"]
        for width in (2048, 8192, 65536, 262144):
            for dtype in ("i32", "i64"):
                sig = dict(
                    zip(
                        fn.arg_names,
                        ["*fp32", "*" + dtype, "*i1", "*i32"] + ["constexpr"] * 6,
                        strict=True,
                    )
                )
                constants = dict(
                    out_stride=2176, N=width, R=4, K=512, OUT_BLOCK=4096, TILE=1024
                )
                obj = triton.compile(
                    triton.compiler.ASTSource(fn, signature=sig, constexprs=constants),
                    target=GPUTarget("cuda", 80, 32),
                    options={"num_warps": 8},
                )
                assert obj.asm["cubin"] and ".target sm_80" in obj.asm["ptx"]
                assert obj.metadata.shared <= 163840
                print(
                    "PASS SM80",
                    width,
                    dtype,
                    len(obj.asm["cubin"]),
                    obj.metadata.shared,
                )


if __name__ == "__main__":
    main()
