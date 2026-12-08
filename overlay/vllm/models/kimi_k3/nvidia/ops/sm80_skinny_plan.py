# SPDX-License-Identifier: Apache-2.0
"""Hardware-measured CuTe skinny GEMM plans for SM80 C1 and DSpark verify."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm as sg

def fingerprint():
    import cutlass
    root=Path(sg.__file__).parent
    return dict(device_capability=list(torch.cuda.get_device_capability()),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                cuda=torch.version.cuda,cutlass=getattr(cutlass,"__version__","unknown"),
                hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest()
                        for p in ("skinny_gemm.py","_skinny_gemm.py")})

@lru_cache(maxsize=1)
def measured_plan():
    name=os.environ.get("KIMI_SM80_SKINNY_PLAN")
    if not name:
        return {}
    data=json.loads(Path(name).read_text())
    if data.get("schema")!=1 or data.get("runtime")!=fingerprint():
        raise ValueError("SM80 skinny plan runtime mismatch; regenerate")
    plan={}
    for key,value in data["winners"].items():
        m,n,k=map(int,key.split("x"))
        c=sg.SkinnyGemmConfig(**value)
        if not (1<=m<=16 and c.num_rows==m and c.block_size in (32,64,96,128,160,192,224,256)
                and c.outputs_per_block in (1,2,3,4,6,8)
                and c.k_unroll in (1,2,4) and c.vector_width in (2,4,8)
                and n%c.outputs_per_block==0 and k%(c.block_size*c.vector_width)==0
                and c.static_k in (None,k)):
            raise ValueError(f"invalid skinny GEMM plan for {key}")
        plan[m,n,k]=c
    return plan

def warmup():
    if os.environ.get("KIMI_SM80_SKINNY_PLAN"):
        sg.shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16,measured_plan().values())

def try_skinny(x,w):
    if not (x.ndim==2 and w.ndim==2 and 1<=x.shape[0]<=16
            and x.shape[1]==w.shape[1] and x.dtype==w.dtype==torch.bfloat16
            and x.is_cuda and x.device==w.device and w.is_contiguous()):
        return None
    c=measured_plan().get((x.shape[0],w.shape[0],w.shape[1]))
    if c is None or not sg.row_stride_ok(x,c) or w.data_ptr()%(c.vector_width*w.element_size()):
        return None
    return sg.shape_dynamic_skinny_gemm(x,w,c)
