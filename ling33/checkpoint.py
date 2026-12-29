"""Header-only audit of unfused Ling FP8 expert tensors in a local snapshot."""

import json
import struct
import sys
from pathlib import Path


def scan(folder):
    c = json.loads((folder / "config.json").read_text())
    t = c["text_config"]
    q = c["quantization_config"]
    if (q["quant_method"], q["weight_block_size"]) != ("fp8", [128, 128]):
        raise ValueError("Expected 128x128 FP8 blocks")
    fields = [
        "num_hidden_layers",
        "first_k_dense_replace",
        "num_experts",
        "moe_intermediate_size",
        "hidden_size",
    ]
    if [t[k] for k in fields] != [72, 4, 512, 1280, 4096]:
        raise ValueError("Unexpected Ling dimensions")
    shards = list(folder.glob("*.safetensors"))
    if not shards:
        raise ValueError("No local safetensors files")
    seen = set()
    for p in shards:
        with p.open("rb") as stream:
            (n,) = struct.unpack("<Q", stream.read(8))
            if not 2 <= n <= 100_000_000:
                raise ValueError(f"Invalid header in {p.name}")
            h = json.loads(stream.read(n))
        payload = p.stat().st_size - 8 - n
        for key, v in h.items():
            if ".mlp.experts." not in key:
                continue
            if key in seen:
                raise ValueError("Duplicate " + key)
            seen.add(key)
            lo, hi = v["data_offsets"]
            if not 0 <= lo < hi <= payload:
                raise ValueError("Truncated " + key)
            validate(key, v)
    for i in range(4, 72):
        for e in range(512):
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                for suffix in ["weight", "weight_scale_inv"]:
                    name = f"model.layers.{i}.mlp.experts.{e}.{proj}.{suffix}"
                    if name not in seen:
                        raise ValueError("Missing or unsupported key layout: " + name)
    print("PASS routed expert headers", len(seen), "entries in", len(shards), "shards")


def validate(key, v):
    shape = [4096, 1280] if ".down_proj." in key else [1280, 4096]
    if key.endswith(".weight"):
        dtypes = {"F8_E4M3": 1, "F8_E4M3FN": 1}
    elif key.endswith(".weight_scale_inv"):
        shape = [d // 128 for d in shape]
        dtypes = {"F32": 4, "BF16": 2, "F16": 2}
    else:
        raise ValueError("Unsupported routed tensor " + key)
    lo, hi = v["data_offsets"]
    if v["shape"] != shape or hi - lo != shape[0] * shape[1] * dtypes.get(
        v["dtype"], -1
    ):
        raise ValueError(f"Unexpected shape/dtype/bytes for {key}: {v}")


if __name__ == "__main__":
    scan(Path(sys.argv[1]))
