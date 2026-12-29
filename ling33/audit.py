"""CPU checks on selected definitions in a pinned vLLM checkout. No CUDA imports."""

import ast
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch

root = Path(sys.argv[1]).resolve() / "vllm"
layers = "model_executor/layers/"
ling = "models/bailing_v3/common/"
quant = layers + "quantization/utils/"
moe = layers + "fused_moe/"


def functions(file, names, owner=None):
    path = root / (file + ".py")
    tree = ast.parse(path.read_text())
    if owner:
        tree = next(
            x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == owner
        )
    defs = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)}
    return "\n".join(ast.unparse(defs[name]) for name in names.split()) + "\n"


def methods(path, owner, names):
    import textwrap

    return (
        "class "
        + owner
        + ":\n"
        + textwrap.indent(functions(path, names, owner), "    ")
    )


def load():
    code = "from __future__ import annotations\n"
    code += functions("distributed/utils", "get_default_pp_partition get_pp_indices")
    code += functions(
        "transformers_utils/configs/bailing_moe_v3_vl", "_build_layer_types"
    )
    code += functions(moe + "expert_map_manager", "determine_expert_map")
    code += methods(
        moe + "routed_experts",
        "RoutedExperts",
        "_load_model_weight_or_group_weight_scale _load_w13 _load_w2 _get_hidden_dim _narrow_expert_data_for_padding",
    )
    code += functions(
        quant + "marlin_utils",
        "marlin_moe_padded_intermediate get_scale_perms marlin_permute_scales",
    )
    code += functions(
        quant + "marlin_utils_fp8",
        "prepare_fp8_moe_layer_for_marlin fp8_fused_exponent_bias_into_scales pack_fp8_to_int32",
    )
    code += functions(
        ling + "quantization",
        "_is_block_fp8_config _get_block_fp8_mlp_padded_intermediate_size _maybe_pad_block_fp8_shared_expert_checkpoint_tensor",
    )
    code += functions(ling + "weights", "merge_ling_mla_weights")
    code += functions(
        layers + "mamba/gdn/kimi_gdn_linear_attn", "_make_fused_conv1d_weight_loader"
    )
    code += methods(
        layers + "mamba/mamba_utils",
        "MambaStateShapeCalculator",
        "_orient_conv_shape kda_state_shape",
    )
    code += methods(
        layers + "mamba/mamba_utils", "MambaStateDtypeCalculator", "kda_state_dtype"
    )
    code += functions(
        "models/qwen4_exp/common/qsa_indexer",
        "_logical_to_physical_qsa_slots compressed_qsa_slot_mapping circular_qsa_slot_mapping",
    )
    code += functions("v1/attention/backends/mla/sparse_utils", "flat_kv_row_view")
    code += methods(ling + "model", "BailingMoeV3Model", "forward")
    exec(code, globals())


envs = NS(VLLM_PP_LAYER_PARTITION=None)
logger = NS(warning_once=lambda *a: None)
round_up = lambda a, b: (a + b - 1) // b * b
cdiv = lambda a, b: (a + b - 1) // b
divide = lambda a, b: a // b
lcm = math.lcm
copy_weight_ = lambda dst, src: dst.copy_(src)
PAD_SLOT_ID = -1
get_kv_cache_torch_dtype = lambda cache, model: model if cache == "auto" else None
get_tensor_model_parallel_world_size = lambda: 8
_is_fp8_module_excluded = lambda *args: False
Fp8Config = NS
IntermediateTensors = dict


def marlin():
    global ops
    layer = RoutedExperts()
    layer.moe_config = NS(
        tp_shard_with_padding=False,
        is_act_and_mul=True,
        moe_parallel_config=NS(tp_size=1),
    )
    # One full-size local expert, tagged independent gate/up/down and block scales.
    layer.num_experts, layer.hidden_size, layer.intermediate_size_per_partition = (
        1,
        4096,
        1280,
    )
    layer.orig_dtype, layer.weight_block_size = torch.bfloat16, [128, 128]
    data = []
    for scale in (False, True):
        n, k = (10, 32) if scale else (1280, 4096)
        dtype = torch.float32 if scale else torch.float8_e4m3fn
        gate_up, down = (
            torch.empty(2 * n, k, dtype=dtype),
            torch.empty(k, n, dtype=dtype),
        )
        for name, dim, target in [
            ("w3", 0, gate_up),
            ("w2", 1, down),
            ("w1", 0, gate_up),
        ]:
            src = torch.rand((k, n) if dim else (n, k)).to(dtype)
            layer._load_model_weight_or_group_weight_scale(
                dim, target, name, src, 0, is_scale=scale
            )
            actual = target if dim else target.chunk(2)[int(name == "w3")]
            assert torch.equal(actual.view(torch.uint8), src.view(torch.uint8))
        data.extend([gate_up[None], down[None]])
    calls = []

    def boundary(b_q_weight, size_k, size_n, num_bits):
        # Stop at the CUDA-only call. Verify every byte passed to it.
        assert num_bits == 8 and b_q_weight.shape == (size_k // 4, size_n)
        assert torch.equal(
            b_q_weight.T.contiguous().view(torch.uint8),
            data[len(calls)][0].view(torch.uint8),
        )
        calls.append((size_k, size_n))
        return b_q_weight

    ops = NS(gptq_marlin_repack=boundary)
    result = prepare_fp8_moe_layer_for_marlin(layer, *data)
    assert calls == [(4096, 2560), (1280, 4096)]
    for s, packed in zip(data[2:], result[2:]):
        expected = s.bfloat16().transpose(1, 2).repeat_interleave(128, -1)
        restored = packed.reshape(-1, 8, 8).transpose(1, 2).reshape_as(expected)
        assert torch.isfinite(restored).all()
        assert torch.equal(restored.float() * 2.0**-120, expected.float())
    print(
        "PASS full-size FP8 routed expert, W13/W2, block scales, Marlin input bytes (CUDA repack stubbed)"
    )
    cfg = NS(moe_shared_expert_intermediate_size=1280, num_shared_experts=1)
    for name, dim, count in [
        ("gate_proj", 0, 1),
        ("up_proj", 0, 1),
        ("gate_up_proj", 0, 2),
        ("down_proj", 1, 1),
    ]:
        for suffix, n, pad, k in [
            ("weight", 1280, 2048, 128),
            ("weight_scale_inv", 10, 16, 32),
        ]:
            src = torch.randn(n * count, k)
            if dim:
                src = src.T.contiguous()
            if suffix == "weight":
                src = src.to(torch.float8_e4m3fn)
            full = _maybe_pad_block_fp8_shared_expert_checkpoint_tensor(
                NS(weight_block_size=[128, 128]),
                cfg,
                "model.layers.4.mlp.shared_experts." + name + "." + suffix,
                src,
            )
            for piece, ref in zip(full.chunk(count, dim), src.chunk(count, dim)):
                assert piece.shape[dim] == pad
                assert torch.equal(piece.narrow(dim, 0, n).float(), ref.float())
                assert not piece.narrow(dim, n, pad - n).float().any()
    print("PASS shared expert gate/up/fused/down TP8 weight + scale padding")


def topology():
    global is_conv_state_dim_first
    types = _build_layer_types(72, ([1] * 7 + [0]) * 9)
    for partition in (None, "38,34"):
        envs.VLLM_PP_LAYER_PARTITION = partition
        seen = []
        for pp in range(2):
            lo, hi = get_pp_indices(72, pp, 2)
            seen.extend(range(lo, hi))
            routed = hi - max(4, lo)
            full = types[lo:hi].count("full_attention")
            print(
                "PP",
                pp,
                "layers",
                lo,
                hi - 1,
                "KDA",
                hi - lo - full,
                "CSA",
                full,
                "MoE",
                routed,
                "routed FP8 GiB/rank",
                routed * 64 * 3 * 1280 * 4096 / 2**30,
            )
        assert seen == list(range(72))
    for ds in (False, True):
        is_conv_state_dim_first = lambda: ds
        conv, state = MambaStateShapeCalculator.kda_state_shape(8, 64, 128)
        assert conv == ((3072, 3) if ds else (3, 3072)) and state == (8, 128, 128)
        assert MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto") == (
            torch.bfloat16,
            torch.float32,
        )
    src = torch.arange(3 * 8192 * 4).reshape(3, 8192, 4).float()
    shards = []
    for tp in range(8):
        dest = torch.empty(3072, 1, 4)
        loader = _make_fused_conv1d_weight_loader([8192] * 3, 8, tp)
        for i in (2, 0, 1):
            loader(dest, src[i], i)
        shards.append(dest.view(3, 1024, 4))
    assert torch.equal(torch.cat(shards, 1), src)
    print("PASS TP8 KDA conv loader and DS/SD state geometry")
    k = torch.randn(64, 128, 512, dtype=torch.bfloat16)
    v = torch.randn(64, 512, 128, dtype=torch.bfloat16)
    base = "model.layers.7.attention."
    ((key, merged),) = merge_ling_mla_weights([(base + "w_vc", v), (base + "w_kc", k)])
    assert key == "model.layers.7.self_attn.kv_b_proj.weight"
    assert torch.equal(merged.view(64, 256, 512), torch.cat([k, v.mT], 1))
    print("PASS split MLA checkpoint projection merge")


def cache():
    for block in [16, 32, 64, 128, 256]:
        size = block // 4
        pos = torch.arange(8192).repeat(2)
        requests = torch.arange(2).repeat_interleave(8192)
        table = torch.randperm(2 * 8192 // block).reshape(2, -1) + 1
        slots = compressed_qsa_slot_mapping(table, requests, pos, size, 4)
        valid = pos % 4 == 3
        assert (slots[~valid] == -1).all()
        assert torch.equal(
            slots[valid],
            (table[requests, pos // block] * size + pos % block // 4)[valid],
        )
        assert slots[valid].unique().numel() == 4096
        ring = circular_qsa_slot_mapping(
            table, requests, pos, 4, torch.tensor([0, 8192, 16384])
        )
        assert (ring >= 0).sum() == 8 and ring[ring >= 0].unique().numel() == 8
        assert (
            circular_qsa_slot_mapping(
                torch.zeros(1, 1), torch.tensor([0]), torch.tensor([3]), 4
            ).item()
            == -1
        )
        # Multiple layers share a block. Never address another layer's rows.
        buf = torch.zeros(4, 3, block, 576, dtype=torch.bfloat16)
        rows, stride = flat_kv_row_view(buf[:, 1], block)
        assert stride == block * 3
        rows[3 * stride + block - 1].fill_(1)
        assert buf[3, 1, -1].sum() == 576 and buf.sum() == 576
    print(
        "PASS 2 requests x 8192, 5 block sizes, ring wrap/null, compressed slots and strided MLA"
    )


if __name__ == "__main__":
    load()
    torch.manual_seed(77)
    marlin()
    topology()
    cache()
