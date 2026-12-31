"""Compile isolated Ling-shaped BF16/FP8 SM80 Marlin MoE specializations, no GPU."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("src", type=Path, help="Unmodified pinned vLLM source")
p.add_argument("--torch-include", type=Path)
args = p.parse_args()
if not args.torch_include:
    import torch

    args.torch_include = Path(torch.__file__).parent / "include"
src = args.src.resolve() / "csrc"
moe = Path("moe/marlin_moe_wna16")
patch = Path(__file__).resolve().with_name("marlin_64949.patch")
nvcc = os.environ.get("NVCC", "nvcc")
print(subprocess.check_output([nvcc, "--version"], text=True).strip())
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    d = root / "csrc" / moe
    d.mkdir(parents=True)
    for name in ("kernel.h", "marlin_template.h"):
        shutil.copy(src / moe / name, d)
    if (
        hashlib.sha256((d / "marlin_template.h").read_bytes()).hexdigest()
        != "859b4dc5d242c0a7b1799680eca44c13a5fbfc319738d29c429b357d7b6d7d54"
    ):
        raise ValueError("Expected unmodified e48a6315 Marlin header")
    # The upstream generator deletes generated files. Run only in a scratch dir.
    subprocess.run(
        [
            sys.executable,
            str(src / "quantization/marlin/generate_kernels.py"),
            "8.0",
            str(d),
        ],
        check=True,
    )
    source = (d / "sm80_kernel_bfloat16_fe4m3fn_bfloat16.cu").read_text()
    lines = [
        l
        for l in source.splitlines()
        if not l.startswith("template ")
        or (
            "vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), vllm::kBFloat16.id()"
            in l
            and ", true, 4, 8, false>" in l
        )
    ]
    selected = [l for l in lines if l.startswith("template ")]
    assert len(selected) == 3, selected
    for line in selected:
        threads, nb = map(
            int, re.search(r", (\d+), 1, (\d+), \d+, true,", line).groups()
        )
        red_off = threads // (nb * 8) // 2
        assert red_off >= 1
        print("threads", threads, "tile_n", nb * 16, "red_off", red_off)
    cu = d / "ling.cu"
    cu.write_text("\n".join(lines) + "\n")
    for arm in ("base", "barrier"):
        if arm == "barrier":
            subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
        header = (d / "marlin_template.h").read_bytes()
        print(arm, "header", hashlib.sha256(header).hexdigest(), flush=True)
        ptx = root / (arm + ".ptx")
        cubin = root / (arm + ".cubin")
        subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "--expt-relaxed-constexpr",
                "-static-global-template-stub=false",
                "-arch=sm_80",
                "-lineinfo",
                "-ptx",
                "-I" + str(src),
                "-I" + str(args.torch_include),
                str(cu),
                "-o",
                str(ptx),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(Path(shutil.which(nvcc)).parent / "ptxas"),
                "-arch=sm_80",
                "-lineinfo",
                str(ptx),
                "-o",
                str(cubin),
            ],
            check=True,
        )
        kernels = ptx.read_text().split(".visible .entry ")[1:]
        assert len(kernels) == 3 and cubin.read_bytes()[:4] == b"\x7fELF"
        counts = {
            k.split("(")[0].strip(): len(re.findall(r"bar(?:rier)?\.sync", k))
            for k in kernels
        }
        assert len(counts) == 3 and min(counts.values()) > 0
        if arm == "base":
            baseline = counts
        else:
            assert counts == {k: v + 1 for k, v in baseline.items()}, counts
        print(
            "PASS",
            arm,
            "SM80 cubin bytes",
            cubin.stat().st_size,
            "PTX barrier counts",
            list(counts.values()),
        )
