"""Single idle SM80, no checkpoint. Compare KDA states and CUDA graph latency."""

import statistics
import torch
from vllm.models.bailing_v3.common.ops.fused_recurrent import (
    fused_recurrent_kda_packed_decode as packed,
)
from vllm.model_executor.layers.fused_moe.experts.ling_sm80_align import (
    align,
    canonical,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

assert torch.cuda.get_device_capability() == (8, 0)
torch.manual_seed(33)
torch.set_default_device("cuda")


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    return graph, out


def us(graph):
    samples = []
    for _ in range(7):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(200):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 5)
    return round(statistics.median(samples), 3)


for n in [1, 2, 4, 8]:
    x = torch.randn(n, 3072, dtype=torch.bfloat16)
    g = torch.randn(1, n, 8, 128, dtype=torch.bfloat16)
    beta = torch.randn(1, n, 16, dtype=torch.bfloat16)[:, :, :8]
    a, bias = torch.randn(8), torch.randn(8, 128)
    idx = torch.arange(1, n + 1, dtype=torch.int32)
    initial = torch.randn(n + 1, 131072 + 256)
    states = {bv: initial.clone() for bv in [32, 16, 8]}

    def call(bv):
        st = states[bv][:, :131072].view(-1, 8, 128, 128)
        return packed(x, g, beta, a, bias, -5.0, st, idx, sm80_bv=bv)[0]

    graphs = {bv: capture(lambda: call(bv)) for bv in states}
    for st in states.values():
        st.copy_(initial)
    for step in range(16):
        x.normal_()
        g.normal_()
        beta.normal_()
        idx.copy_(idx.roll(1))
        for bv, (graph, out) in graphs.items():
            graph.replay()
            if bv != 32:
                torch.testing.assert_close(out, graphs[32][1], atol=0, rtol=0)
                torch.testing.assert_close(states[bv], states[32], atol=0, rtol=0)
    print(
        "KDA graph us", n, {bv: us(pair[0]) for bv, pair in graphs.items()}, flush=True
    )
    em = torch.full((512,), -1, dtype=torch.int32)
    em[:64] = torch.arange(64, dtype=torch.int32)
    ids = torch.randint(512, (n, 8), dtype=torch.int32)
    ids[:, 0] = 1
    stock, so = capture(
        lambda: moe_align_block_size(ids, 8, 512, em, ignore_invalid_experts=True)
    )
    fast, fo = capture(lambda: align(ids, em))
    stock.replay()
    fast.replay()
    assert canonical(so, ids.numel()) == canonical(fo, ids.numel())
    print("EP8 align graph us", n, dict(stock=us(stock), active=us(fast)), flush=True)


def compare_marlin():
    # Adapt Kimi's full W13 -> activation -> W2 -> reduction test to FP8 EP8.
    from types import SimpleNamespace
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        prepare_fp8_moe_layer_for_marlin,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.scalar_type import scalar_types

    e, k, n = 64, 4096, 1280
    layer = SimpleNamespace(
        num_experts=e,
        hidden_size=k,
        intermediate_size_per_partition=n,
        weight_block_size=[128, 128],
        orig_dtype=torch.bfloat16,
    )

    def fp8(dim1, dim2):
        return torch.randn(e, dim1, dim2, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    w1, w2, s1, s2 = prepare_fp8_moe_layer_for_marlin(
        layer,
        fp8(2 * n, k),
        fp8(k, n),
        torch.full((e, 20, 32), 1 / 64),
        torch.full((e, 32, 10), 1 / 32),
    )
    workspace = get_marlin_workspace(w1.device)
    mapping = torch.full((512,), -1, dtype=torch.int32)
    mapping[::8] = torch.arange(e, dtype=torch.int32)
    for rows in (1, 4, 8):
        x = torch.randn(rows, k, dtype=torch.bfloat16)
        weights = torch.rand(rows, 8).softmax(-1)
        for pattern in ("local", "mixed", "remote"):
            ids = torch.arange(8, dtype=torch.int32).expand(rows, 8).contiguous() * 8
            if pattern == "mixed":
                ids[:, 1:] += 1
            if pattern == "remote":
                ids += 1

            def run(mode):
                return fused_marlin_moe(
                    hidden_states=x,
                    w1=w1,
                    w2=w2,
                    bias1=None,
                    bias2=None,
                    w1_scale=s1,
                    w2_scale=s2,
                    topk_weights=weights,
                    topk_ids=ids,
                    quant_type_id=scalar_types.float8_e4m3fn.id,
                    global_num_experts=512,
                    expert_map=mapping,
                    workspace=workspace,
                    ling_align=mode,
                )

            ref = run("off")
            assert torch.isfinite(ref).all()
            if pattern == "remote":
                assert not torch.count_nonzero(ref)
            else:
                assert torch.count_nonzero(ref)
            for mode in ("shadow", "on"):
                torch.testing.assert_close(run(mode), ref, atol=0, rtol=0)
            stock, so = capture(lambda: run("off"))
            fast, fo = capture(lambda: run("on"))
            stock.replay()
            fast.replay()
            torch.testing.assert_close(so, ref, atol=0, rtol=0)
            torch.testing.assert_close(fo, ref, atol=0, rtol=0)
            print(
                "FP8 Marlin graph us",
                rows,
                pattern,
                dict(stock=us(stock), active=us(fast)),
                flush=True,
            )


compare_marlin()
