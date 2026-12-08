# SPDX-License-Identifier: Apache-2.0
"""Hardware/source-bound selection of measured SM80 fusion configurations."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from vllm.triton_utils import triton

def fingerprint(device=None):
    root=Path(__file__).resolve().parents[4]
    paths=(
        "models/kimi_k3/nvidia/ops/sm80_kda_verify.py",
        "models/kimi_k3/nvidia/ops/sm80_fusion_plan.py",
        "models/kimi_k3/nvidia/kda.py",
        "model_executor/layers/fused_moe/experts/sm80_mxfp4_fused.py",
        "model_executor/layers/fused_moe/experts/marlin_moe.py",
        "model_executor/layers/quantization/utils/mxfp8_utils.py",
        "model_executor/layers/mamba/ops/causal_conv1d.py",
        "models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py",
    )
    p=torch.cuda.get_device_properties(device)
    return dict(gpu=p.name, capability=[p.major,p.minor],
                memory=p.total_memory, sms=p.multi_processor_count,
                cuda=torch.version.cuda, torch=torch.__version__,
                triton=triton.__version__,
                sources={x:hashlib.sha256((root/x).read_bytes()).hexdigest() for x in paths})

@lru_cache(maxsize=8)
def _load(name,device):
    p=json.loads(Path(name).read_text())
    if p.get("schema")!=1 or p.get("runtime")!=fingerprint(device):
        raise RuntimeError("SM80 fusion plan runtime/source mismatch; re-run component sweep")
    return p

def active_plan(device):
    name=os.environ.get("KIMI_SM80_FUSION_PLAN")
    if not name:
        return None
    return _load(name,device.index)

def moe_config(p,k,n,m,qdq,has_map,e,ge,r):
    q=p.get("moe")
    if not q:
        return None
    if ([k,n]!=q["shape"] or [e,ge,r]!=q["routing"] or m not in q["rows"] or
        bool(qdq) not in q["qdq"] or ("ep" if has_map else "tp")!=q["mode"]):
        return None
    return tuple(q["config"])

def kda_config(p,h,w,nr,layout):
    q=p.get("kda")
    if not q:
        return None
    if h!=q["heads"] or w!=q["width"] or nr not in q["requests"] or layout not in q["layouts"]:
        return None
    return tuple(q["config"])
