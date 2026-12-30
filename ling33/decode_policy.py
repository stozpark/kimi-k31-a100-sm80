"""Execute patched CPU dispatch branches without importing the vLLM CUDA extension."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock

import torch

root = Path(sys.argv[1]) / "vllm"
ar = (root / "distributed/device_communicators/cuda_communicator.py").read_text()
csa = (root / "models/bailing_v3/nvidia/ops/csa.py").read_text()


def snippet(src, first, last):
    import textwrap

    return textwrap.dedent(src[src.index(first) : src.index(last, src.index(first))])


setup = snippet(ar, "        extra = getattr(config,", "        # PyTorch's NCCL")
decode = snippet(
    csa, "        decode_mode = extra.get(", "        if self.sm80_decode:\n"
)
ar_func = next(
    n
    for n in ast.walk(ast.parse(ar))
    if isinstance(n, ast.FunctionDef) and n.name == "all_reduce"
)
# Use the real function with a mock FlashInfer candidate as the fallback.
envs = NS(VLLM_BATCH_INVARIANT=False)
current_platform = NS(is_cuda=lambda: True)
logger = Mock()
exec(ast.get_source_segment(ar, ar_func))
with patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)) as cap:
    for name, world, flag, enabled, invariant, arch, want in [
        ("tp:0", 8, True, True, False, 80, True),
        ("tp:1", 8, True, True, False, 80, True),
        ("tp:0", 4, True, True, False, 80, False),
        ("etp:0", 8, True, True, False, 80, False),
        ("pp:0", 8, True, True, False, 80, False),
        ("tp:0", 8, False, True, False, 80, False),
        ("tp:0", 8, True, False, False, 80, False),
        ("tp:0", 8, True, True, True, 80, False),
        ("tp:0", 8, True, True, False, 90, False),
    ]:
        cap.return_value = divmod(arch, 10)
        envs.VLLM_BATCH_INVARIANT = invariant
        comm = NS(world_size=world, device=None)
        exec(
            setup,
            globals(),
            dict(
                self=comm,
                config=NS(additional_config={"ling_tp8_ar": flag}),
                unique_name=name,
                use_custom_allreduce=enabled,
            ),
        )
        assert comm._ling_tp8 == want
    print("PASS TP/ETP/PP, TP size, override, invariant, architecture")
    for rows, width, dtype, admit, want in [
        (1, 4096, torch.bfloat16, True, True),
        (8, 4096, torch.bfloat16, True, True),
        (9, 4096, torch.bfloat16, True, False),
        (0, 4096, torch.bfloat16, True, False),
        (1, 4096, torch.bfloat16, False, False),
        (1, 4096, torch.float16, True, False),
        (1, 2048, torch.bfloat16, True, False),
    ]:
        comm = NS(
            _ling_tp8=True,
            _ling_tp8_used=False,
            ca_comm=NS(should_custom_ar=lambda _: admit, custom_all_reduce=lambda _: 1),
            fi_ar_comm=NS(
                disabled=False, should_use_fi_ar=lambda _: True, all_reduce=lambda _: 2
            ),
            pynccl_comm=None,
            qr_comm=None,
            fi_pcie_ipc_ar_comm=None,
        )
        assert all_reduce(comm, torch.empty(rows, width, dtype=dtype)) == (
            1 if want else 2
        )
        assert comm._ling_tp8_used == want
    print("PASS small BF16 TP8 priority, width/dtype/rows/topology fallback")
    for mode, eager, arch, blocks, spec, want in [
        ("off", True, 80, 2048, False, False),
        ("on", False, 80, 262144, False, True),
        ("shadow", True, 80, 2048, False, True),
        ("on", True, 80, 262145, False, False),
        ("on", True, 80, 511, False, False),
        ("on", True, 90, 2048, False, False),
        ("on", True, 80, 2048, True, False),
        ("shadow", False, 80, 2048, False, None),
    ]:
        cap.return_value = divmod(arch, 10)
        layer = NS(
            n_heads=32,
            head_dim=128,
            ratio=4,
            budget=2048,
            speculative=spec,
            max_decode_blocks=blocks,
        )
        try:
            exec(
                decode,
                globals(),
                dict(
                    self=layer,
                    extra={"ling_sm80_decode": mode},
                    vllm_config=NS(model_config=NS(enforce_eager=eager)),
                ),
            )
        except ValueError as e:
            assert want is None and "shadow requires eager" in str(e)
        else:
            assert layer.sm80_decode is want
    print("PASS SM80 selector mode, graph, capacity, speculative guards")

shadow = snippet(
    csa,
    "                # Same scores and visible lengths.",
    "            elif fused_select:",
)
for corrupt in [False, True]:
    ref = torch.arange(2051).repeat(2, 1)
    output = torch.full((2, 2176), -1)

    def select(s, l, v, out, r, b):
        out[:, :2051] = ref
        out[1, 2050] += int(corrupt)

    try:
        exec(
            shadow,
            globals(),
            dict(
                valid=torch.tensor([True, True]),
                rows=slice(0, 2),
                logical=torch.tensor([2051, 2052]),
                scores=None,
                self=NS(ratio=4, budget=2048),
                csa_select_tokens=lambda *args: ref,
                select_decode_indices=select,
                start=4,
                output=output,
            ),
        )
    except RuntimeError as e:
        assert corrupt and "row=5" in str(e)
    else:
        assert (
            not corrupt
            and torch.equal(output[:, :2051], ref)
            and (output[:, 2051:] == -1).all()
        )
print("PASS shadow mismatch injection, padded columns")
