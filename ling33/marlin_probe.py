"""Isolate FP8 Marlin W13/W2 repeatability on one idle SM80. No model files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch


def block_size(rows):
    return next(
        b for b in (8, 16, 32, 48, 64) if math.ceil(rows / 8) * 8 / 64 / b < 0.9
    )


def routes(rows):
    # One local choice per token, seven off-rank. Repeated local expert
    # isolates order changes; vary its slot so W2 route addresses differ.
    ids = torch.arange(64, 72, dtype=torch.int32).repeat(rows, 1)
    idx = torch.arange(rows)
    ids[idx, idx % 8] = 0
    em = torch.full((512,), -1, dtype=torch.int32)
    em[:64] = torch.arange(64, dtype=torch.int32)
    return ids, em


def frozen(ids, em, block, reverse=False):
    groups = {}
    for i, g in enumerate(ids.flatten().tolist()):
        e = int(em[g])
        if e >= 0:
            groups.setdefault(e, []).append(i)
    tokens = []
    experts = []
    for e, group in sorted(groups.items()):
        if reverse:
            group.reverse()
        padded = group + [ids.numel()] * (-len(group) % block)
        tokens.extend(padded)
        experts.extend([e] * (len(padded) // block))
    total = len(tokens)
    capacity = min(ids.numel() * block, ids.numel() + len(em) * (block - 1))
    assert 0 < total <= capacity
    tokens.extend([ids.numel()] * (capacity - total))
    experts.extend([-1] * (math.ceil(capacity / block) - len(experts)))
    return tuple(torch.tensor(x, dtype=torch.int32) for x in (tokens, experts, [total]))


def digest(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def check_layout(layout, ids, em, block):
    tokens, experts, total = layout
    n = int(total.item())
    assert 0 < n <= len(tokens) and n % block == 0
    order = tokens[:n].cpu().long()
    local = experts[: n // block].cpu().repeat_interleave(block)
    assert ((order >= 0) & (order <= ids.numel())).all()
    keep = order < ids.numel()
    valid = order[keep]
    target = em[ids.flatten().long()]
    assert torch.equal(valid.sort().values, torch.where(target >= 0)[0])
    assert torch.equal(local[keep], target[valid])
    return digest(order)


def run(args):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        prepare_fp8_moe_layer_for_marlin,
    )
    from vllm.scalar_type import scalar_types

    assert torch.cuda.get_device_capability() == (8, 0)
    torch.manual_seed(64949)
    layer = SimpleNamespace(
        num_experts=64,
        hidden_size=4096,
        intermediate_size_per_partition=1280,
        weight_block_size=[128, 128],
        orig_dtype=torch.bfloat16,
    )

    def fp8(n, k):
        return torch.randn(64, n, k, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )

    w1, w2, s1, s2 = prepare_fp8_moe_layer_for_marlin(
        layer,
        fp8(2560, 4096),
        fp8(4096, 1280),
        torch.full((64, 20, 32), 1 / 64, device="cuda"),
        torch.full((64, 32, 10), 1 / 32, device="cuda"),
    )
    workspace = get_marlin_workspace(w1.device)
    manifest = {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "weights": [digest(t) for t in (w1, w2, s1, s2)],
        "cases": {},
    }
    for rows in args.rows:
        block = block_size(rows)
        ids, em = routes(rows)
        active = torch.where(em[ids.long().flatten()] >= 0)[0].cuda()
        layouts = {
            arm: tuple(t.cuda() for t in frozen(ids, em, block, arm == "reverse"))
            for arm in ("fixed", "reverse")
        }
        ci, ce = ids.cuda(), em.cuda()
        weights = torch.rand(rows, 8, device="cuda").softmax(-1)
        for name, q, s, k, n, top in [
            ("w13", w1, s1, 4096, 2560, 8),
            ("w2", w2, s2, 1280, 4096, 1),
        ]:
            # W2 deliberately receives independent fixed activations.
            m = rows * 8 // top
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(rows * 8, n, device="cuda", dtype=torch.bfloat16)
            for arm in args.align:
                trials = []
                for _ in range(args.repeat):
                    layout = (
                        layouts[arm]
                        if arm in layouts
                        else moe_align_block_size(
                            ci, block, 512, ce, ignore_invalid_experts=True
                        )
                    )
                    order = check_layout(layout, ids, em, block)
                    out.fill_(torch.nan)
                    actual = ops.moe_wna16_marlin_gemm(
                        x,
                        out,
                        q,
                        None,
                        s,
                        None,
                        None,
                        workspace,
                        *layout,
                        weights,
                        moe_block_size=block,
                        top_k=top,
                        mul_topk_weights=top == 1,
                        b_q_type=scalar_types.float8_e4m3fn,
                        size_m=m,
                        size_n=n,
                        size_k=k,
                        use_atomic_add=False,
                        use_fp32_reduce=True,
                        is_zp_float=False,
                    )
                    local = actual.index_select(0, active)
                    assert torch.isfinite(local).all() and torch.count_nonzero(local)
                    trials.append({"order": order, "result": digest(local)})
                key = f"{rows}-{name}-{arm}"
                manifest["cases"][key] = {
                    "x": digest(x),
                    "router": digest(weights),
                    "trials": trials,
                }
                print(
                    key,
                    "orders",
                    len({t["order"] for t in trials}),
                    "outputs",
                    len({t["result"] for t in trials}),
                    flush=True,
                )
            if "fixed" in args.align:
                ref = manifest["cases"][f"{rows}-{name}-fixed"]["trials"][0]["result"]
                for arm in args.align:
                    trial = manifest["cases"][f"{rows}-{name}-{arm}"]["trials"]
                    print(
                        rows,
                        name,
                        arm,
                        "different from first fixed",
                        sum(t["result"] != ref for t in trial),
                    )
    return manifest


def compare(a, b):
    if a["weights"] != b["weights"] or a["cases"].keys() != b["cases"].keys():
        raise ValueError("Different packed weights or cases")
    identical = True
    for key, x in a["cases"].items():
        y = b["cases"][key]
        if (x["x"], x["router"]) != (y["x"], y["router"]):
            raise ValueError("Different activation/router input: " + key)
        left, right = ({t["result"] for t in arm["trials"]} for arm in (x, y))
        if (
            key.endswith(("-fixed", "-reverse"))
            and len({t["order"] for t in x["trials"] + y["trials"]}) != 1
        ):
            raise ValueError("Changed fixed route order")
        identical &= len(left | right) == 1
        print(
            key,
            "distinct outputs A/B",
            len(left),
            len(right),
            "all identical",
            len(left | right) == 1,
        )
    return identical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument(
        "--rows", type=int, nargs="+", choices=[1, 8, 2048], default=[1, 8, 2048]
    )
    parser.add_argument(
        "--align",
        choices=["fixed", "reverse", "native"],
        nargs="+",
        default=["fixed", "reverse", "native"],
    )
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.compare:
        if not compare(*(json.loads(p.read_text()) for p in args.compare)):
            raise SystemExit(1)
    else:
        if not args.out or args.out.exists() or args.repeat < 1:
            parser.error("Provide a new output path and positive repeat count")
        data = run(args)
        with args.out.open("x") as f:
            json.dump(data, f, indent=2)
