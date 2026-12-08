# SPDX-License-Identifier: Apache-2.0
"""Measured-only BF16 GEMV for SM80. No global architecture spoof or quantization change."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from vllm.triton_utils import tl,triton

@triton.jit
def _gemv(x,w,p,y,N:tl.constexpr,K:tl.constexpr,
          BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    s=tl.program_id(1)
    kk=tl.arange(0,BK)
    acc=tl.full((BN,BK),0,tl.float32)
    for step in range(tl.cdiv(K,BK*SPLIT)):
        k=(step*SPLIT+s)*BK+kk
        xx=tl.load(x+k,k<K,other=0).to(tl.float32)
        ww=tl.load(w+n[:,None]*K+k[None,:],
                   (n[:,None]<N)&(k[None,:]<K),other=0).to(tl.float32)
        acc+=ww*xx[None,:]
    z=tl.sum(acc,axis=1)
    if SPLIT==1:
        tl.store(y+n,z,n<N)
    else:
        tl.store(p+s*N+n,z,n<N)

@triton.jit
def _finish(p,y,N:tl.constexpr,SPLIT:tl.constexpr,BN:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    s=tl.arange(0,SPLIT)
    z=tl.load(p+s[:,None]*N+n[None,:],n[None,:]<N,other=0)
    tl.store(y+n,tl.sum(z,axis=0),n<N)

def gemv(x,w,config):
    bn,bk,split=map(int,config)
    assert bn in (2,4,8,16) and bk in (128,256,512) and split in (1,2,4,8,16)
    n,k=w.shape
    assert x.shape==(1,k) and x.dtype==w.dtype==torch.bfloat16
    assert x.is_contiguous() and w.is_contiguous() and x.device==w.device
    y=torch.empty((1,n),dtype=x.dtype,device=x.device)
    p=torch.empty((split,n),dtype=torch.float32,device=x.device) if split>1 else y
    _gemv[(triton.cdiv(n,bn),split)](x,w,p,y,n,k,bn,bk,split,num_warps=4)
    if split>1:
        _finish[(triton.cdiv(n,128),)](p,y,n,split,128,num_warps=4)
    return y

@lru_cache(maxsize=1)
def measured_plan():
    name=os.environ.get("KIMI_SM80_GEMV_PLAN")
    if not name:
        return {}
    data=json.loads(Path(name).read_text())
    if data.get("schema")!=1 or data.get("device_capability")!=[8,0]:
        raise ValueError("invalid measured SM80 GEMV plan")
    if data.get("gpu")!=torch.cuda.get_device_name() or data.get("torch")!=torch.__version__:
        raise ValueError("GEMV plan runtime/GPU mismatch; regenerate the plan")
    if data.get("cuda")!=torch.version.cuda or data.get("triton")!=triton.__version__ or data.get("kernel_sha256")!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("GEMV plan CUDA/Triton/kernel mismatch; regenerate the plan")
    return {tuple(map(int,key.split("x"))):tuple(value)
            for key,value in data["winners"].items()}

def try_gemv(x,w):
    if x.ndim!=2 or x.shape[0]!=1 or w.ndim!=2 or x.shape[1]!=w.shape[1]:
        return None
    if not (x.is_cuda and x.device==w.device and x.dtype==w.dtype==torch.bfloat16
            and x.is_contiguous() and w.is_contiguous()):
        return None
    config=measured_plan().get(tuple(w.shape))
    return gemv(x,w,config) if config is not None else None
