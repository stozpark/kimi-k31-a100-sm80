#!/usr/bin/env python3
"""Verify production overlay bytes against the installed package or source tree."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def check_overlay(source=None):
    overlay = ROOT / "overlay"
    manifest = json.loads((overlay / "manifest.json").read_text())
    verify_build_inputs = source is not None
    if source is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.origin:
            raise RuntimeError("vLLM is not installed")
        source = Path(spec.origin).resolve().parent.parent
    source = Path(source)
    verified, errors = {}, []
    for entry in manifest["files"]:
        rel = entry["path"]
        if not rel.startswith("vllm/") and not (verify_build_inputs and (rel == "CMakeLists.txt" or rel.startswith("csrc/"))):
            continue
        expected = hashlib.sha256((overlay / rel).read_bytes()).hexdigest()
        p = source / rel
        actual = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        if actual != expected:
            errors.append(rel)
        verified[rel] = actual
    if errors:
        raise RuntimeError("Missing/mismatched overlay files: " + ", ".join(errors))
    return {"upstream_commit": manifest["upstream_commit"],
            "source": str(source), "files": verified}

def check_gpu():
    import torch
    if not (torch.version.cuda or "").startswith("13."):
        raise RuntimeError("CUDA 13.x PyTorch build required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError("Eight visible A100 GPUs per serving node required")
    for i in range(8):
        p = torch.cuda.get_device_properties(i)
        if (p.major,p.minor) != (8,0) or "A100" not in p.name or p.total_memory < 75*2**30:
            raise RuntimeError(f"Unexpected GPU {i}: {p}")
    return {"cuda": torch.version.cuda, "gpus": torch.cuda.device_count()}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    out = check_overlay(a.source)
    if a.gpu:
        out.update(check_gpu())
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
