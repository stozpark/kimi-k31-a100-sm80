"""Launcher, KDA tile fallback and EP8 shadow injection checks. No built vLLM."""

import ast
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

root = Path(sys.argv[1]) / "vllm"
with tempfile.TemporaryDirectory() as td:
    exe = Path(td) / "vllm"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    exe.chmod(0o755)
    ok = bad = 0
    for graph, bv, mode in itertools.product(
        ["eager", "decode"], ["8", "16", "32", "4"], ["on", "off", "shadow", "bad"]
    ):
        r = subprocess.run(
            ["bash", str(Path(__file__).with_name("serve.sh")), "model"],
            env=dict(
                PATH=td + ":" + os.environ["PATH"],
                LING_KDA_BV=bv,
                LING_MARLIN_ALIGN=mode,
                LING_GRAPH=graph,
            ),
            capture_output=True,
            text=True,
        )
        if bv == "4" or mode == "bad" or (graph == "decode" and mode == "shadow"):
            assert r.returncode == 2 and not r.stdout
            bad += 1
            continue
        args = r.stdout.splitlines()
        cfg = json.loads(args[args.index("--additional-config") + 1])
        assert cfg["ling_marlin_align"] == mode and cfg["ling_kda_bv"] == int(bv)
        assert r.returncode == 0 and cfg["kda_decode_backend"] == "triton"
        ok += 1
    print("PASS launch", ok, "valid", bad, "rejected")

src = (root / "models/bailing_v3/common/ops/fused_recurrent.py").read_text()
fn = next(
    n
    for n in ast.parse(src).body
    if isinstance(n, ast.FunctionDef) and n.name == "fused_recurrent_kda_packed_decode"
)
seen = []


class Kernel:
    def __getitem__(self, grid):
        return lambda **kw: seen.append((grid, kw["BV"], kw["num_warps"]))


fused_recurrent_kda_packed_decode_kernel = Kernel()
next_power_of_2 = lambda x: 1 << (x - 1).bit_length()
cdiv = lambda a, b: (a + b - 1) // b
current_platform = NS(is_arch_support_pdl=lambda: False)
exec(ast.get_source_segment(src, fn))
for b, bv, dtype, sd, expected in [
    (1, 8, torch.bfloat16, torch.float32, 8),
    (8, 16, torch.bfloat16, torch.float32, 16),
    (9, 8, torch.bfloat16, torch.float32, 32),
    (1, 8, torch.float16, torch.float32, 32),
    (1, 16, torch.bfloat16, torch.bfloat16, 32),
    (1, 4, torch.bfloat16, torch.float32, 32),
]:
    fused_recurrent_kda_packed_decode(
        torch.empty(b, 3072, dtype=dtype),
        torch.empty(1, b, 8, 128, dtype=dtype),
        torch.empty(1, b, 8, dtype=dtype),
        torch.empty(8),
        torch.empty(8, 128),
        -5.0,
        torch.empty(10, 8, 128, 128, dtype=sd),
        torch.arange(b, dtype=torch.int32),
        sm80_bv=bv,
    )
    assert seen[-1] == ((128 // expected, b * 8), expected, 4)
print("PASS KDA C1/C8 launch grids, batch, state, activation and invalid tile fallback")

ns = "vllm.model_executor.layers.fused_moe.experts.ling_sm80_align"
base = root / "model_executor/layers/fused_moe/experts"
src = (base / "marlin_moe.py").read_text()
code = textwrap.dedent(
    src[src.index("    layout = None") : src.index("    assert activation is not None")]
)
helper = base / "ling_sm80_align.py"
exec(helper.read_text()[helper.read_text().index("def canonical(") :])
ids = torch.arange(8).view(1, 8)
stock = (torch.arange(8, dtype=torch.int32), torch.tensor([0]), torch.tensor([8]))
for mode, admit, corrupt in [
    ("off", True, False),
    ("on", True, False),
    ("on", False, False),
    ("shadow", True, False),
    ("shadow", True, True),
]:
    trial = (stock[0].flip(0), torch.tensor([int(corrupt)]), stock[2])
    mock = NS(
        eligible=lambda *args: admit,
        align=Mock(return_value=trial),
        canonical=canonical,
    )
    old = Mock(return_value=stock)
    scope = dict(
        torch=torch,
        ling_align=mode,
        quant_type_id=1,
        scalar_types=NS(float8_e4m3fn=NS(id=1)),
        hidden_states=torch.empty(1, 4096, dtype=torch.bfloat16),
        K=4096,
        E=64,
        global_num_experts=512,
        topk_ids=ids,
        expert_map=None,
        block_size_m=8,
        moe_align_block_size=old,
    )
    with patch.dict(sys.modules, {ns: mock, "vllm.logger": NS(init_logger=Mock())}):
        try:
            exec(code, scope)
        except RuntimeError as exc:
            assert corrupt and "alignment mismatch" in str(exc)
        else:
            use = mode == "on" and admit
            assert not corrupt and scope["layout"] is (trial if use else stock)
            assert old.called != use
print(
    "PASS EP8 dispatch, fallback, equivalent route permutations and injected shadow mismatch"
)
