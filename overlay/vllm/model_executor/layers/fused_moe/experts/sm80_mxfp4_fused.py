# SPDX-License-Identifier: Apache-2.0
"""Experimental low-M MXFP4/SiTU route fusion on SM80.

Read the pinned GPTQ-Marlin repack layout directly: no second weight copy,
no full dequantization, no architecture spoof. Only the BF16 activation
path of bias-free MXFP4 SiTU experts is eligible. Prefill and unsupported
configurations stay on Marlin. Both GEMMs round at the stock BF16 boundaries.
"""
import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton, tldevice
from vllm.v1.attention.ops.common import (
    e4m3_uint8_to_f32,
    f32_to_e4m3_uint8,
)


from vllm.model_executor.layers.quantization.utils.sm80_qdq import (
    EPILOGUE_CONFIGS, epilogue_config, round_e4m3_to_f32,
)

logger = init_logger(__name__)


@triton.jit
def _local_expert(ids, emap, row, E:tl.constexpr, GE:tl.constexpr,
                  HAS_MAP:tl.constexpr):
    g = tl.load(ids + row).to(tl.int64)
    if HAS_MAP:
        e = tl.load(emap + g, (g >= 0) & (g < GE), other=-1).to(tl.int64)
    else:
        e = g
    return e, (e >= 0) & (e < E)


@triton.jit
def _weight_bf16(w, scale, e, n, k, N:tl.constexpr, K:tl.constexpr, valid):
    # gptq_marlin_repack.cu: 16x64 tile, 128 int32 words.
    # Inverse of tc_col/th_id/warp_id and pack_idx={0,2,4,6,1,3,5,7}.
    nr = n[:,None] % 64
    kr = k[None,:] % 16
    lane = (nr % 8) * 4 + (kr % 8) // 2
    word = ((k[None,:] // 16) * (N // 64) + n[:,None] // 64) * 128
    word += lane * 4 + nr // 16
    nibble = (kr // 8) + 2 * ((nr % 16) // 8) + 4 * (kr % 2)
    mask = valid & (n[:,None] < N) & (k[None,:] < K)
    bits = tl.load(w + e * (N*K//8) + word, mask, other=0).to(tl.uint32)
    c = (bits >> (4*nibble)) & 15
    mag = c & 7
    # E2M1: 0, .5, 1, 1.5, 2, 3, 4, 6; sign bit at bit 3.
    value = tl.where(mag < 4, mag.to(tl.float32)*.5,
                     tl.where(mag < 6, mag.to(tl.float32)-2.,
                              (mag.to(tl.float32)-4.)*2.))
    value = tl.where((c & 8)!=0, -value, value)
    # marlin_permute_scales: transpose each 8x8 tile, then [0,2,1,3].
    p = (nr % 8)*8 + nr//8
    p = (p//4)*4 + tl.where(p%4==1, 2, tl.where(p%4==2,1,p%4))
    si = (k[None,:]//32)*N + (n[:,None]//64)*64 + p
    sb = tl.load(scale + e*(N*K//32) + si, mask, other=127).to(tl.int32)
    # E8M0 code 0 is 2^-127 (subnormal fp32); 255 is NaN.
    s = tl.where(sb>0, sb<<23, 1<<22).to(tl.float32,bitcast=True)
    s = tl.where(sb==255, float("nan"), s)
    return (value*s).to(tl.bfloat16)


@triton.jit
def _weight(w, scale, e, n, k, N:tl.constexpr, K:tl.constexpr, valid):
    # Keep the original vector path's FP32 accumulation contract unchanged.
    return _weight_bf16(w, scale, e, n, k, N, K, valid).to(tl.float32)


@triton.jit
def _situ(g,u,BETA:tl.constexpr, LINEAR:tl.constexpr):
    # Match the stock tanhf form and BF16 boundary; avoid cancellation
    # in 2*sigmoid(x)-1 near zero.
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    a = (0.5*BETA)*tldevice.tanh(g/BETA)*(1.+tldevice.tanh(g*.5))
    if LINEAR>0.:
        u=LINEAR*tldevice.tanh(u/LINEAR)
    return (a*u).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qdq32(x, BN:tl.constexpr, DIRECT_ROUND:tl.constexpr=False):
    # Exactly the upstream MXFP8 per-32 scale rule, with the existing SM80
    # software E4M3 codec, avoiding an unsupported native FP8 cast.
    x=tl.reshape(x,(BN//32,32))
    a=tl.maximum(tl.max(tl.abs(x),1),1.1754943508222875e-38)
    sb=tl.minimum(tl.maximum(tl.ceil(tl.log2(a/448.))+127.,0.),254.)
    scaled=x*tl.exp2(127.-sb[:,None])
    b=sb.to(tl.int32)
    s=tl.where(b>0,b<<23,1<<22).to(tl.float32,bitcast=True)
    if DIRECT_ROUND:
        q=round_e4m3_to_f32(scaled)
    else:
        q=e4m3_uint8_to_f32(f32_to_e4m3_uint8(scaled))
    return tl.reshape(q*s[:,None],(BN,))


@triton.jit
def _gate_up(X,W,S,Ids,Map,Act,E:tl.constexpr,GE:tl.constexpr,
             K:tl.constexpr,N:tl.constexpr,R:tl.constexpr,
             BN:tl.constexpr,BK:tl.constexpr,BETA:tl.constexpr,
             LINEAR:tl.constexpr,HAS_MAP:tl.constexpr,QDQ:tl.constexpr):
    r=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    e, valid=_local_expert(Ids,Map,r,E,GE,HAS_MAP)
    if not valid:
        tl.store(Act+r*N+n,0.,n<N)
        return
    m=r//R
    gate=tl.full((BN,BK),0,tl.float32)
    up=tl.full((BN,BK),0,tl.float32)
    for step in range(tl.cdiv(K,BK)):
        k=step*BK+tl.arange(0,BK)
        x=tl.load(X+m*K+k,k<K,other=0.).to(tl.float32)
        wg=_weight(W,S,e,n,k,2*N,K,valid & (tl.program_id(1)*BN<N))
        wu=_weight(W,S,e,n+N,k,2*N,K,valid & (tl.program_id(1)*BN<N))
        gate+=wg*x[None,:]
        up+=wu*x[None,:]
    z=_situ(tl.sum(gate,1),tl.sum(up,1),BETA,LINEAR)
    if QDQ:
        z=_qdq32(z,BN)
    tl.store(Act+r*N+n,z,n<N)


@triton.jit
def _down_reduce(Act,W,S,Ids,Map,Router,Out,Partial,
                 E:tl.constexpr,GE:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
                 R:tl.constexpr,G:tl.constexpr,RG:tl.constexpr,
                 BN:tl.constexpr,BK:tl.constexpr,HAS_MAP:tl.constexpr):
    m=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    group=tl.program_id(2)
    total=tl.full((BN,),0,tl.float32)
    for j in tl.range(RG):
        route=group*RG+j
        if route<R:
            row=m*R+route
            e, valid=_local_expert(Ids,Map,row,E,GE,HAS_MAP)
            if valid:
                acc=tl.full((BN,BK),0,tl.float32)
                for step in range(tl.cdiv(N,BK)):
                    k=step*BK+tl.arange(0,BK)
                    x=tl.load(Act+row*N+k,k<N,other=0.).to(tl.float32)
                    w=_weight(W,S,e,n,k,K,N,valid)
                    acc+=w*x[None,:]
                # Match Marlin: convert both GEMM2 result and router weight
                # to BF16, multiply, round each route, then reduce in FP32.
                score=tl.load(Router+row).to(tl.bfloat16).to(tl.float32)
                z=tl.sum(acc,1).to(tl.bfloat16).to(tl.float32)
                total+=(z*score).to(tl.bfloat16).to(tl.float32)
    if G==1:
        tl.store(Out+m*K+n,total,n<K)
    else:
        tl.store(Partial+(m*G+group)*K+n,total,n<K)


@triton.jit
def _merge(P,O,K:tl.constexpr,G:tl.constexpr,BG:tl.constexpr,BN:tl.constexpr):
    m=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    g=tl.arange(0,BG)
    v=tl.load(P+(m*G+g[:,None])*K+n[None,:],
              (g[:,None]<G)&(n[None,:]<K),other=0.)
    tl.store(O+m*K+n,tl.sum(v,0),n<K)


def try_fused_mxfp4(x,w1,w2,s1,s2,ids,router,expert_map,output,
                     beta,linear_beta,qdq,*,config=None):
    """Return False (before touching output) for an unsupported layout."""
    if not (current_platform.is_cuda() and current_platform.is_device_capability(80)):
        return False
    if x.ndim!=2 or ids.ndim!=2 or w1.ndim!=3 or w2.ndim!=3 or output.shape!=x.shape:
        return False
    m,k=x.shape
    e=w1.shape[0]
    n=w2.shape[1]*16
    r=ids.shape[1]
    if not (1<=m<=8 and 1<=r<=32 and e>0 and
            64<=k<=8192 and 64<=n<=4096 and k%64==n%64==0 and
            beta is not None and beta>0 and
            w1.shape==(e,k//16,4*n) and w2.shape==(e,n//16,2*k) and
            s1.shape==(e,k//32,2*n) and s2.shape==(e,n//32,k) and
            ids.shape==(m,r) and router.shape==(m,r) and
            ids.dtype in (torch.int32,torch.int64) and router.dtype==torch.float32 and
            x.dtype==output.dtype==torch.bfloat16 and
            w1.dtype==w2.dtype==torch.int32 and
            s1.dtype==s2.dtype==torch.float8_e8m0fnu and
            all(t.is_cuda and t.device==x.device and t.is_contiguous()
                for t in (x,w1,w2,s1,s2,ids,router,output))):
        return False
    if expert_map is not None and not (expert_map.ndim==1 and expert_map.is_contiguous()
                and expert_map.device==x.device and expert_map.dtype in (torch.int32,torch.int64)):
        return False
    if config is None:
        from vllm.models.kimi_k3.nvidia.ops.sm80_fusion_plan import active_plan, moe_config
        plan=active_plan(x.device)
        if plan is not None:
            config=moe_config(plan,k,n,m,qdq,expert_map is not None,
                              e,e if expert_map is None else expert_map.numel(),r)
            if config is None:
                return False
    bn,bk,rg=config if config is not None else (
        int(os.environ.get("KIMI_SM80_MOE_TILE_N","32")),
        int(os.environ.get("KIMI_SM80_MOE_TILE_K","64")),
        int(os.environ.get("KIMI_SM80_MOE_ROUTE_GROUP","2")))
    if bn not in (16,32,64) or bk not in (32,64,128) or rg not in (1,2,4,8,16,32):
        raise ValueError("invalid SM80 MoE tile configuration")
    if n%bn or k%bn or (qdq and bn<32):
        return False
    logger.info_once("SM80 fused packed MXFP4/SiTU route path selected (M<=8).")
    ge=e if expert_map is None else expert_map.numel()
    emap=ids if expert_map is None else expert_map
    a=torch.empty((m*r,n),device=x.device,dtype=x.dtype)
    g=triton.cdiv(r,rg)
    p=torch.empty((m,g,k),device=x.device,dtype=torch.float32) if g>1 else output
    _gate_up[(m*r,triton.cdiv(n,bn))](x,w1,s1.view(torch.uint8),ids,emap,a,
           e,ge,k,n,r,bn,bk,float(beta),float(linear_beta or 0.),
           expert_map is not None,qdq,num_warps=4)
    _down_reduce[(m,triton.cdiv(k,bn),g)](a,w2,s2.view(torch.uint8),ids,emap,router,
           output,p,e,ge,k,n,r,g,rg,bn,bk,expert_map is not None,num_warps=4)
    if g>1:
        _merge[(m,triton.cdiv(k,128))](p,output,k,g,triton.next_power_of_2(g),128,num_warps=4)
    return True


@triton.jit
def _situ_qdq_epilogue(X,Y,ROWS:tl.constexpr,N:tl.constexpr,
                       BETA:tl.constexpr,LINEAR:tl.constexpr,BN:tl.constexpr,
                       DIRECT_ROUND:tl.constexpr=False):
    # Preserve the already-rounded Marlin W13 BF16 output. Do not replace
    # either tensor-core GEMM. QDQ groups stay aligned at 32 channels.
    r=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    g=tl.load(X+r*2*N+n,n<N,other=0.)
    u=tl.load(X+r*2*N+N+n,n<N,other=0.)
    z=_qdq32(_situ(g,u,BETA,LINEAR),BN,DIRECT_ROUND)
    tl.store(Y+r*N+n,z,n<N)


def try_marlin_situ_qdq(x,out,beta,linear_beta,*,config=None):
    """Fuse stock SiTU and MXFP8 QDQ, leaving both Marlin GEMMs unchanged."""
    if not (x.is_cuda and current_platform.is_cuda() and current_platform.is_device_capability(80)):
        return False
    if not (x.ndim==out.ndim==2 and x.dtype==out.dtype==torch.bfloat16
            and x.device==out.device and x.is_contiguous() and out.is_contiguous()
            and x.shape==(out.shape[0],2*out.shape[1])
            and 0<out.shape[0]<=256 and out.shape[1]>0
            and out.shape[1]%32==0 and beta is not None and beta>0):
        return False
    rows,n=out.shape
    bn,warps,direct=epilogue_config() if config is None else config
    if (bn,warps) not in EPILOGUE_CONFIGS or not isinstance(direct,bool):
        raise ValueError("invalid SM80 epilogue QDQ config")
    if config is None and (bn,warps,direct)!=(128,4,False):
        logger.info_once("SM80 Marlin SiTU-QDQ: tile=%d warps=%d direct_round=%s", bn,warps,direct)
    _situ_qdq_epilogue[(rows,triton.cdiv(n,bn))](
        x,out,rows,n,float(beta),float(linear_beta or 0.),bn,
        DIRECT_ROUND=direct,num_warps=warps)
    return True
