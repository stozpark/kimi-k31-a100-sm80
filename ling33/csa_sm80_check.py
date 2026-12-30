"""CPU selector, cross-compile, interpreter or single-A100 synthetic parity."""

import ast
import os
import runpy
import sys
import tempfile
from pathlib import Path

import torch
import triton

ops = Path(sys.argv[1]) / "vllm/models/bailing_v3/nvidia/ops"
gpu = "--gpu" in sys.argv
interpret = os.getenv("TRITON_INTERPRET") == "1"
device = "cuda" if gpu else "cpu"
torch.manual_seed(73)
if gpu:
    assert not interpret and torch.cuda.get_device_capability() == (8, 0)
    torch.backends.cuda.matmul.allow_tf32 = False

src = (
    (ops / "csa_sm80.py")
    .read_text()
    .replace(
        "from vllm.triton_utils import tl, triton",
        "import triton, triton.language as tl",
    )
)
ref = (ops / "csa.py").read_text()
for node in ast.parse(ref).body:
    if isinstance(node, ast.FunctionDef) and node.name in (
        "csa_select_tokens",
        "csa_dense_indices",
        "csa_block_scores",
    ):
        src += "\n" + ast.get_source_segment(ref, node) + "\n"

with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "actual.py"
    f.write_text(src)
    m = runpy.run_path(str(f))
    if not interpret and not gpu:
        from triton.backends.compiler import GPUTarget

        fn = m["_rank_pairs"]
        sig = dict(
            zip(
                fn.arg_names,
                [
                    "*fp16",
                    "*fp16",
                    "*fp32",
                    "*fp32",
                    "*i64",
                    "i32",
                    "i32",
                    "i32",
                    "constexpr",
                ],
                strict=True,
            )
        )
        obj = triton.compile(
            triton.compiler.ASTSource(fn, signature=sig, constexprs={"N": 64}),
            target=GPUTarget("cuda", 80, 32),
            options={"num_warps": 4},
        )
        assert obj.asm["cubin"] and "mma.sync" in obj.asm["ptx"]
        print("PASS SM80 MMA cubin", len(obj.asm["cubin"]), "bytes")
    if not interpret:
        for blocks in [513, 514, 2049, 32768, 65537, 131072, 262144]:
            scores = torch.randint(-3, 4, (9, blocks), device=device).float()
            scores[0] = 0.0
            scores[0, ::2] = -0.0
            scores[1] = torch.randn(blocks, device=device)
            scores[2] = -torch.inf
            lengths = blocks * 4 + torch.arange(-5, 4, device=device, dtype=torch.int32)
            bits = scores.view(torch.int32)
            ids = torch.arange(blocks, device=device)
            rank = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long() * 1048576 - ids
            rank.masked_fill_(ids >= lengths[:, None] // 4, -(1 << 62))
            expected = m["csa_select_tokens"](scores, lengths, 4, 2048)
            assert torch.equal(m["_expand"](rank, lengths), expected), blocks
        print(
            "PASS 63 selector rows through 262144 blocks including ties, signed zero and tails"
        )
    if interpret or gpu:
        cases = [(2045, 11), (2052, 4), (2199, 7), (2051, 2), (2049, 129), (4037, 9)]
        if gpu:
            cases.extend([(32768, 131), (1048543, 33)])
        for prefix, n in cases:
            blocks = (prefix + n) // 4

            def inputs(*shape):
                return torch.randint(-4, 5, shape, device=device).to(
                    torch.float8_e4m3fn
                )

            q, k = inputs(n, 32, 128), inputs(blocks, 128)
            w = torch.randint(-3, 4, (n, 32), device=device).float()
            if prefix == 4037:
                q = (
                    (torch.randn(n, 32, 128, device=device) * 64)
                    .clamp(-448, 448)
                    .to(torch.float8_e4m3fn)
                )
                k = (
                    (torch.randn(blocks, 128, device=device) * 64)
                    .clamp(-448, 448)
                    .to(torch.float8_e4m3fn)
                )
                w = torch.randn(n, 32, device=device).bfloat16().float()
            w[0].zero_()
            s = torch.randint(1, 4, (blocks,), device=device).float()
            out = torch.full((n + 2, 2176), -1, dtype=torch.int32, device=device)
            m["sm80_prefill"](q, k, w, s, prefix, out[1:-1])
            for lo in range(0, n, 4):
                scores = m["csa_block_scores"](q[lo : lo + 4], k, w[lo : lo + 4]) * s
                lengths = prefix + lo + 1 + torch.arange(len(scores), device=device)
                expected = m["csa_select_tokens"](scores, lengths, 4, 2048)
                assert torch.equal(
                    out[1 + lo : 1 + lo + len(scores), :2051], expected
                ), (prefix, lo)
            assert (out[:, 2051:] == -1).all() and (out[[0, -1]] == -1).all()
        print("PASS end-to-end synthetic score and token IDs, padded output", cases)

if not gpu and not interpret:
    from types import SimpleNamespace
    import textwrap

    # Check the production shadow comparison, including its live-request mask.
    body = ref.split("            if shadow is not None:\n", 1)[1].split(
        "        tail_slots = raw.tail_slots", 1
    )[0]
    compare = compile(textwrap.dedent(body), "csa-shadow", "exec")
    baseline = torch.arange(2176).repeat(5, 1)
    shadow = baseline[1:4].clone()
    ns = dict(
        self=SimpleNamespace(topk_indices_buffer=baseline),
        start=1,
        end=4,
        shadow=shadow,
        live=torch.tensor([False, True]),
        req=1,
        prefix=2049,
    )
    shadow[0, 2051] = -1
    exec(compare, ns)
    shadow[2, 2050] = -1
    ns["req"] = 0
    exec(compare, ns)
    ns["req"] = 1
    try:
        exec(compare, ns)
    except RuntimeError as exc:
        assert "request=1 prefix=2049 row=2" in str(exc)
    else:
        raise AssertionError("missed injected shadow mismatch")
    print("PASS shadow mismatch injection, padded columns and null request")
