"""Cross-compile or interpret the actual Ling packed KDA decode kernel."""

import math
import re
import os
import runpy
import tempfile
from pathlib import Path
import torch
import triton
from audit import root, ling

src = (root / (ling + "ops/fused_recurrent.py")).read_text()
start = src.index(
    '@triton.jit(do_not_specialize=["stride_beta_token", "stride_state_indices"])'
)
end = src.index("def fused_recurrent_kda_packed_decode(", start)
with tempfile.TemporaryDirectory() as d:
    file = Path(d) / "packed.py"
    # Interpreter patches module attributes, not the FLA exp/log aliases.
    body = src[start:end]
    if os.environ.get("TRITON_INTERPRET") == "1":
        body = re.sub(r"(?<![.\w])(exp|log)\(", r"tl.\1(", body)
    file.write_text(
        "import triton, triton.language as tl\nexp, log = tl.exp, tl.log\n" + body
    )
    kernel = runpy.run_path(str(file))["fused_recurrent_kda_packed_decode_kernel"]

constants = dict(
    scale=128**-0.5,
    stride_mixed_token=3072,
    stride_g_token=1024,
    stride_state_token=8 * 128 * 128 + 256,
    H=8,
    K=128,
    V=128,
    BK=128,
    BV=32,
    SOFTPLUS_THRESHOLD=20.0,
    USE_LOWER_BOUND=True,
    launch_pdl=False,
)


def compile_sm80():
    from triton.backends.compiler import GPUTarget

    types = "*bf16 *bf16 *bf16 *fp32 *fp32 *bf16 *fp32 *i32 fp32".split()
    sig = dict(zip(kernel.arg_names[:9], types, strict=True))
    for n in kernel.arg_names[9:]:
        sig[n] = "constexpr" if n in constants else "i32"
    ast = triton.compiler.ASTSource(kernel, signature=sig, constexprs=constants)
    binary = triton.compile(
        ast, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4, "num_stages": 2}
    )
    assert binary.asm["cubin"] and ".target sm_80" in binary.asm["ptx"]
    print("PASS SM80 BF16 packed KDA decode, cubin bytes", len(binary.asm["cubin"]))


def interpret():
    torch.manual_seed(2026)
    buf = torch.randn(4, constants["stride_state_token"])
    state = buf[:, : 8 * 128 * 128].view(4, 8, 128, 128)
    guard = buf[:, -256:].clone()
    ref = state.clone()
    a = torch.randn(8)
    bias = torch.randn(8, 128)
    for ids in [[2, 1, 0], [1, 2, -1], [3, 1, 0]]:
        x = torch.randn(3, 3072).bfloat16()
        g = torch.randn(3, 8, 128).bfloat16()
        beta = torch.randn(3, 16).bfloat16()[:, :8]
        # FP32 output isolates recurrence math from interpreter BF16 truncation.
        out = torch.full((3, 8, 128), torch.nan)
        indices = torch.tensor(ids, dtype=torch.int32)
        kernel[(128 // constants["BV"], 24)](
            x,
            g,
            beta,
            a,
            bias,
            out,
            state,
            indices,
            -5.0,
            stride_beta_token=16,
            stride_state_indices=1,
            **constants,
        )
        for row, i in enumerate(ids):
            if i <= 0:
                assert out[row].eq(0).all()
                continue
            q, k, v = x[row].float().reshape(3, 8, 128)
            q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / math.sqrt(128)
            k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            decay = (
                -5 * torch.sigmoid(a.exp()[:, None] * (g[row].float() + bias))
            ).exp()
            ref[i] *= decay[:, None, :]
            delta = (v - (ref[i] @ k.unsqueeze(-1)).squeeze(-1)) * beta[
                row
            ].float().sigmoid()[:, None]
            ref[i] += delta[:, :, None] * k[:, None, :]
            expected = (ref[i] @ q.unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(out[row], expected, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(state, ref, rtol=1e-4, atol=2e-6)
        assert torch.equal(buf[:, -256:], guard)
    print(
        "PASS KDA recurrence vs torch, 3 steps, 8 heads, slot reorder, null, pad, strided state"
    )


for bv in (32, 16, 8):
    constants["BV"] = bv
    print("BV", bv, "C1 CTAs", 8 * (128 // bv), flush=True)
    if os.environ.get("TRITON_INTERPRET") == "1":
        interpret()
    else:
        compile_sm80()
