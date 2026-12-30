"""Check actual SM80 paged score early exits feeding the fused radix selector."""

import os
import runpy
import sys
import tempfile
from pathlib import Path

import torch
from decode_check import extract

assert os.getenv("TRITON_INTERPRET") == "1"
root = Path(sys.argv[1]) / "vllm"
ops = root / "models/bailing_v3/nvidia/ops"
code = "import torch,triton,triton.language as tl\n"
code += extract(root / "v1/attention/ops/common.py", "e4m3_uint8_to_f32")
code += extract(
    ops / "csa_decode.py",
    "_score_paged_keys _csa_order_key _emit_csa_row _select_decode_indices select_decode_indices",
)
code += extract(ops / "csa.py", "csa_dense_indices csa_select_tokens")
torch.manual_seed(125)
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "score.py"
    path.write_text(code)
    funcs = runpy.run_path(str(path))
    lengths = torch.tensor([1, 2048, 2051, 2052, 2055, 2378, 3072])
    n = len(lengths)
    valid = torch.tensor([True] * (n - 1) + [False])
    logical = lengths - 1
    query = torch.randn(n, 32, 128).to(torch.float8_e4m3fn).view(torch.uint8)
    w = torch.randn(n, 32)
    keys = torch.randn(13, 64, 128).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.rand(13, 64)
    table = torch.arange(12, 0, -1, dtype=torch.int32)[None, :]
    req = torch.zeros(n, dtype=torch.int32)

    def score(skip):
        out = torch.full((n, 768), float("nan"))
        funcs["_score_paged_keys"][(n, 12)](
            query,
            w,
            logical,
            req,
            valid,
            table,
            keys,
            scales,
            out,
            4096,
            128,
            1,
            32,
            1,
            12,
            8192,
            128,
            64,
            1,
            4,
            64,
            128,
            32,
            32,
            768,
            64,
            skip,
            True,
        )
        return out

    full = score(0)
    fast = score(512)
    assert fast[:3].isnan().all() and fast[-1].isnan().all()
    for i in (3, 4, 5):
        end = int(lengths[i]) // 4
        torch.testing.assert_close(fast[i, :end], full[i, :end], atol=0, rtol=0)
        assert fast[i, ((end + 63) // 64) * 64 :].isnan().all()
    buf = torch.full((n, 2176), -1, dtype=torch.int32)
    funcs["select_decode_indices"](fast, logical, valid, buf, 4, 2048)
    expected = funcs["csa_select_tokens"](full, torch.where(valid, lengths, 0), 4, 2048)
    assert torch.equal(buf[:, :2051], expected) and (buf[:, 2051:] == -1).all()
    print(
        "PASS paged score skip=512 vs full + stable sort, 7 rows, reversed pages, NaN scratch"
    )
