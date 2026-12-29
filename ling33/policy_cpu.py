"""Execute pinned policy functions with device capabilities supplied on CPU."""

import ast
from types import SimpleNamespace as NS, MappingProxyType
import torch
from audit import functions, methods, root, quant, ling

linear = "model_executor/kernels/linear/"
envs = NS(VLLM_BATCH_INVARIANT=False)
platform = NS(sm=80)
current_platform = NS(
    is_cuda=lambda: True, has_device_capability=lambda n: platform.sm >= n
)
prioritize_humming = lambda kernels, cc: kernels
get_current_vllm_config_or_none = lambda: NS(
    kernel_config=NS(linear_backend="marlin", linear_backend_per_quant=None)
)
code = "from __future__ import annotations\n"
code += functions(quant + "quant_utils", "is_layer_skipped")
code += functions(quant + "marlin_utils_fp8", "is_fp8_marlin_supported")
code += functions(linear + "__init__", "_get_linear_backend _resolve_backend_kernels")
code += methods(
    linear + "fp8/marlin",
    "MarlinFp8LinearKernel",
    "is_supported can_implement executed_activation_key",
)
code += methods(
    "distributed/device_communicators/custom_all_reduce",
    "CustomAllreduce",
    "should_custom_ar",
)
code += functions(
    ling + "../nvidia/ops/csa", "pool_csa_keys csa_pool_chunk csa_chunk_positions"
)
code += functions("distributed/utils", "is_weak_contiguous")
exec(
    code.replace("from vllm.config import get_current_vllm_config_or_none", "pass"),
    globals(),
)


def literal(path, cls, key):
    tree = ast.parse((root / (path + ".py")).read_text())
    c = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
    return ast.literal_eval(
        next(
            x.value
            for x in c.body
            if isinstance(x, ast.Assign) and x.targets[0].id == key
        )
    )


mapping = literal(ling + "model", "BailingMoeV3ForCausalLM", "packed_modules_mapping")
base = "model.layers.7.self_attn."
fused = base + "fused_qkv_a_proj"
excluded = [base + "q_a_proj", base + "kv_a_proj_with_mqa"]


def skip(items, mp):
    return is_layer_skipped("language_model." + fused, items, mp, match_mode="suffix")


old = mapping.copy()
old.pop("fused_qkv_a_proj")
assert not skip(excluded, old) and skip(excluded, mapping)
assert not skip([], mapping) and skip([fused], mapping)
for item in excluded:
    try:
        skip([item], mapping)
    except ValueError:
        pass
    else:
        raise AssertionError("mixed quantization accepted")
print("PASS fused MLA old mapping miss reproduced, both/none/direct/mixed exclusions")
m = MarlinFp8LinearKernel
m.backend = literal(linear + "fp8/marlin", "MarlinFp8LinearKernel", "backend")
assert _resolve_backend_kernels(
    [NS(backend="triton"), m],
    "test",
    quantization="fp8_block_w8a8",
    compute_capability=80,
) == [m]
for platform.sm, envs.VLLM_BATCH_INVARIANT, expected in [
    (80, False, True),
    (70, False, False),
    (80, True, False),
]:
    assert m.is_supported()[0] == expected
assert (
    m.can_implement(NS(weight_shape=(2112, 4096)))[0]
    and m.executed_activation_key("fp8") is None
)
print("PASS explicit Marlin filter and SM80 eligibility, SM70 and invariant rejection")
ar = CustomAllreduce()
ar.world_size = 8
ar.mnnvl_only = ar.batch_invariant = False
ar.max_size = 8 * 1024**2
for ar.disabled, ar.fully_connected, n, expected in [
    (False, True, 4096, True),
    (True, True, 4096, False),
    (False, False, 4096, False),
    (False, True, 4095, False),
    (False, True, 4194304, False),
]:
    assert ar.should_custom_ar(torch.empty(n, dtype=torch.bfloat16)) == expected
print("PASS TP8 custom AR predicate, alignment, topology, disable and byte boundary")
torch.manual_seed(20)
x = torch.randn(16387, 256, dtype=torch.bfloat16)
pos = torch.arange(len(x) * 3).reshape(-1, 3)
bias = torch.randn(4, 128)


def pool(begin, end, step):
    pending = x[:0]
    tail = pos[:0]
    ys = []
    ps = []
    for j in range(begin, end, step):
        z = min(j + step, end)
        y, pending = csa_pool_chunk(pending, x[j:z], 4, True, bias)
        p, tail = csa_chunk_positions(tail, pos[j:z], 4)
        ys.append(y)
        ps.append(p)
    return torch.cat(ys), torch.cat(ps), pending, tail


ref = pool(0, len(x), len(x))
for n in (2048, 4096, 8192, 16384, 2051):
    for prefix in (0, 2048, 8192):
        y, p, pend, t = pool(prefix, len(x), n)
        assert torch.equal(y, ref[0][prefix // 4 :]) and torch.equal(
            p, ref[1][prefix // 4 :]
        )
        assert torch.equal(pend, ref[2]) and torch.equal(t, ref[3])
print(
    "PASS CSA pooling, anchors and tails across 5 chunk sizes x 3 aligned prefix offsets"
)
