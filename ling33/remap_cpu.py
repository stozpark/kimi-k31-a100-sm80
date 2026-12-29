"""Check request, mapped request and workspace bounds on the actual remap kernel."""

import ast, os, runpy, tempfile, textwrap, sys
from pathlib import Path
import torch, triton

p = Path(sys.argv[1]) / "vllm/v1/attention/backends/mla/sparse_utils.py"
source = p.read_text()
node = next(
    x
    for x in ast.walk(ast.parse(source))
    if isinstance(x, ast.FunctionDef) and x.name == "sparse_mla_index_remap_kernel"
)
body = textwrap.dedent(
    "\n".join(source.splitlines()[node.decorator_list[-1].lineno - 1 : node.end_lineno])
)
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "remap.py"
    f.write_text("import triton, triton.language as tl\n" + body)
    fn = runpy.run_path(str(f))[node.name]
for mapping, prefill, compact in [
    (False, False, False),
    (True, False, True),
    (True, True, False),
    (False, True, True),
]:
    C = dict(
        BLOCK_SIZE=16,
        BLOCK_STRIDE_ROWS=32,
        BLOCK_N=4096,
        NUM_TOPK_TOKENS=2176,
        HAS_PREFILL=prefill,
        HAS_IDX_MAPPING=mapping,
        COUNT_VALID=True,
        SINGLE_TILE=True,
        COMPACT_TO_FRONT=compact,
        DCP_SIZE=1,
        DCP_RANK=0,
        DCP_INTERLEAVE=1,
    )
    if os.getenv("TRITON_INTERPRET") != "1":
        from triton.backends.compiler import GPUTarget

        sig = {
            n: ("constexpr" if n in C else "*i32" if n.endswith("_ptr") else "i32")
            for n in fn.arg_names
        }
        obj = triton.compile(
            triton.compiler.ASTSource(fn, signature=sig, constexprs=C),
            target=GPUTarget("cuda", 80, 32),
            options={"num_warps": 8},
        )
        assert obj.asm["cubin"]
    else:

        def ints(x):
            return torch.tensor(x, dtype=torch.int32)

        table = ints([[3, 5], [7, 9]])
        req = ints([0, 1, 2, -1, 99, 3, 0, 1])
        idx = ints([1, 0, -1, 2])
        pref = ints([-1, -1, -1, -1, -1, -1, 0, 1])
        starts = ints([100])
        tok = torch.full((8, 2176), -1, dtype=torch.int32)
        tok[:, :4] = ints([0, 17, 32, -1])
        out = torch.full_like(tok, -7)
        counts = ints([-1] * 8)
        fn[(8, 1)](
            req,
            table,
            tok,
            out,
            counts,
            idx,
            pref,
            starts,
            0,
            2,
            2,
            4,
            1,
            **C,
            bt_stride0=2,
            bt_stride1=1,
            ti_stride0=2176,
            ti_stride1=1,
            out_stride0=2176,
            out_stride1=1,
        )
        ref = torch.full_like(out, -1)
        ref[0, :2] = ints([224, 289] if mapping else [96, 161])
        ref[1, :2] = ints([96, 161] if mapping else [224, 289])
        if prefill:
            ref[6, :2] = ints([100, 117])
        else:
            ref[6:] = ref[:2]
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(counts, (ref >= 0).sum(1).int())
print(
    "PASS remap 4 variants, width 2176",
    "interpreter" if os.getenv("TRITON_INTERPRET") == "1" else "sm80 cubin",
)
