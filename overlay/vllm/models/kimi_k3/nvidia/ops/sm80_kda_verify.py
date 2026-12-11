# SPDX-License-Identifier: Apache-2.0
"""Experimental SM80 KDA multi-token verification.

Two-stage fusion (no Blackwell-only instructions):
  1. Conv4 + SiLU + BF16 boundary + Q/K L2 norm + gate/beta preparation,
     once per request/head. Commit the exact stock sliding conv window.
  2. Register-resident FP32 recurrent state, tiled over V; read prepared
     vectors and write every candidate to its original state slot.

Do not commit the last draft as the accepted state. The next call selects
num_accepted_tokens-1, just like stock speculative KDA. No RecoverSSM,
scheduler, cache allocator, or PP changes. Each CTA owns disjoint cache
channels/rows; never overwrite history while another CTA reads it.
"""
import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton


logger = init_logger(__name__)


@triton.jit
def _sequence(CU, IDX, ACC, r, T, W:tl.constexpr,
              IS:tl.constexpr, AS:tl.constexpr, CS:tl.constexpr,
              SS:tl.constexpr):
    bos=tl.load(CU+r).to(tl.int64)
    eos=tl.load(CU+r+1).to(tl.int64)
    length=eos-bos
    accepted=tl.load(ACC+r*AS).to(tl.int64)
    conv=tl.load(IDX+r*IS).to(tl.int64)
    aok=(accepted>=1)&(accepted<=W)
    initial=tl.load(IDX+r*IS+accepted-1,aok,other=0).to(tl.int64)
    range_ok=(bos>=0)&(eos>=bos)&(eos<=T)
    valid=range_ok&(length>0)&(length<=W)&aok&(conv>0)&(conv<CS)&(initial>0)&(initial<SS)
    return bos,length,accepted,conv,initial,range_ok,valid


@triton.jit(do_not_specialize=["T"])
def _prepare(X,Wgt,Conv,RawG,RawB,A,Dt,CU,IDX,ACC,P,Beta,
             T,H:tl.constexpr,W:tl.constexpr,
             CS:tl.constexpr,SS:tl.constexpr,
             XS:tl.constexpr,WD:tl.constexpr,WW:tl.constexpr,
             C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,
             GS:tl.constexpr,BS:tl.constexpr,IS:tl.constexpr,AS:tl.constexpr,
             LOWER:tl.constexpr,D:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    bos,length,accepted,conv,initial,range_ok,valid=_sequence(
        CU,IDX,ACC,r,T,W,IS,AS,CS,SS)
    if not valid:
        return
    d=tl.arange(0,D)
    # A single CTA owns all Q/K/V channels of this request/head. Other
    # heads never read them. Save the original accepted history in registers
    # before rolling any conv cache values.
    for c in tl.static_range(3):
        ch=(c*H+h)*D+d
        cache=Conv+conv*C0+ch*C1
        previous=cache+(accepted-1)*C2
        h0=tl.load(previous).to(tl.float32)
        h1=tl.load(previous+C2).to(tl.float32)
        h2=tl.load(previous+2*C2).to(tl.float32)
        w=Wgt+ch*WD
        w0=tl.load(w).to(tl.float32)
        w1=tl.load(w+WW).to(tl.float32)
        w2=tl.load(w+2*WW).to(tl.float32)
        w3=tl.load(w+3*WW).to(tl.float32)
        tl.debug_barrier()
        # Match causal_conv1d_update: state is [old1, old2, x0, ..., xL-1].
        tl.store(cache,h1)
        tl.store(cache+C2,h2)
        for t in range(length):
            x=tl.load(X+(bos+t)*XS+ch).to(tl.float32)
            y=h0*w0
            y+=h1*w1
            y+=h2*w2
            y+=x*w3
            y=(y/(1.+tl.exp(-y))).to(tl.bfloat16).to(tl.float32)
            if c<2:
                y=y/tl.sqrt(tl.sum(y*y,0)+1.e-6)
            if c==0:
                y=y*(D**-0.5)
            tl.store(P+((bos+t)*H+h)*4*D+c*D+d,y)
            tl.store(cache+(t+2)*C2,x)
            h0,h1,h2=h1,h2,x

    # The stock recurrence redundantly computes these for each V tile.
    # Prepare exp(gate) and sigmoid(beta) once, in FP32.
    a=exp(tl.load(A+h).to(tl.float32))
    dt=tl.load(Dt+h*D+d).to(tl.float32)
    for t in range(length):
        raw=tl.load(RawG+(bos+t)*GS+h*D+d).to(tl.float32)
        gate=LOWER*tl.sigmoid(a*(raw+dt))
        decay=exp(gate)
        tl.store(P+((bos+t)*H+h)*4*D+3*D+d,decay)
        beta=tl.sigmoid(tl.load(RawB+(bos+t)*BS+h).to(tl.float32))
        tl.store(Beta+(bos+t)*H+h,beta)


@triton.jit(do_not_specialize=["T"])
def _prepare_vector(X,Wgt,Conv,RawG,RawB,A,Dt,CU,IDX,ACC,P,Beta,
                    T,H:tl.constexpr,W:tl.constexpr,
                    CS:tl.constexpr,SS:tl.constexpr,
                    XS:tl.constexpr,WD:tl.constexpr,WW:tl.constexpr,
                    C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,
                    GS:tl.constexpr,BS:tl.constexpr,IS:tl.constexpr,AS:tl.constexpr,
                    LOWER:tl.constexpr,D:tl.constexpr,BT:tl.constexpr):
    # One CTA per (request,head,Q/K/V). Parallelize ALL verify positions.
    # Each CTA owns its cache channels, so it may roll history after loading
    # all original accepted history; no inter-CTA dependency or race.
    r=tl.program_id(0)
    h=tl.program_id(1)
    c=tl.program_id(2)
    bos,length,accepted,conv,initial,range_ok,valid=_sequence(
        CU,IDX,ACC,r,T,W,IS,AS,CS,SS)
    if not valid:
        return
    d=tl.arange(0,D)
    t=tl.arange(0,BT)
    ch=(c*H+h)*D+d
    cache=Conv+conv*C0+ch*C1
    previous=cache+(accepted-1)*C2
    h0=tl.load(previous).to(tl.float32)
    h1=tl.load(previous+C2).to(tl.float32)
    h2=tl.load(previous+2*C2).to(tl.float32)
    acc=tl.full((BT,D),0,tl.float32)
    for j in tl.static_range(4):
        offset=t+j-3
        x=tl.load(X+(bos+offset[:,None])*XS+ch[None,:],
                  (offset[:,None]>=0)&(t[:,None]<length),other=0.).to(tl.float32)
        past=tl.where(offset[:,None]==-3,h0[None,:],
                     tl.where(offset[:,None]==-2,h1[None,:],h2[None,:]))
        x=tl.where(offset[:,None]>=0,x,past)
        w=tl.load(Wgt+ch*WD+j*WW).to(tl.float32)
        acc+=x*w[None,:]
    y=(acc/(1.+tl.exp(-acc))).to(tl.bfloat16).to(tl.float32)
    if c<2:
        y=y/tl.sqrt(tl.sum(y*y,1)[:,None]+1.e-6)
    if c==0:
        y=y*(D**-0.5)
    tl.store(P+((bos+t[:,None])*H+h)*4*D+c*D+d[None,:],
             y,t[:,None]<length)
    x=tl.load(X+(bos+t[:,None])*XS+ch[None,:],
              t[:,None]<length,other=0.)
    tl.debug_barrier()
    tl.store(cache,h1)
    tl.store(cache+C2,h2)
    tl.store(cache[None,:]+(t[:,None]+2)*C2,x,t[:,None]<length)

    if c==2:
        # Fold the independent gate and beta into the V CTA.
        a=exp(tl.load(A+h).to(tl.float32))
        dt=tl.load(Dt+h*D+d).to(tl.float32)
        raw=tl.load(RawG+(bos+t[:,None])*GS+h*D+d[None,:],
                    t[:,None]<length,other=0.).to(tl.float32)
        decay=exp(LOWER*tl.sigmoid(a*(raw+dt[None,:])))
        tl.store(P+((bos+t[:,None])*H+h)*4*D+3*D+d[None,:],
                 decay,t[:,None]<length)
        beta=tl.sigmoid(tl.load(RawB+(bos+t)*BS+h,t<length,other=0.).to(tl.float32))
        tl.store(Beta+(bos+t)*H+h,beta,t<length)


@triton.jit(do_not_specialize=["T"])
def _recur(P,Beta,State,CU,IDX,ACC,Out,
           T,H:tl.constexpr,W:tl.constexpr,
           CS:tl.constexpr,SS:tl.constexpr,IS:tl.constexpr,AS:tl.constexpr,
           ST:tl.constexpr,OS:tl.constexpr,D:tl.constexpr,BV:tl.constexpr,
           NR:tl.constexpr, STATE_LOAD:tl.constexpr, STATE_STORE:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    v=tl.program_id(2)*BV+tl.arange(0,BV)
    k=tl.arange(0,D)
    bos,length,accepted,conv,initial,range_ok,valid=_sequence(
        CU,IDX,ACC,r,T,W,IS,AS,CS,SS)
    # Graph replay may have fewer real query tokens than the captured tensor.
    # Only the last request CTA owns the trailing padded output rows.
    if r == NR-1:
        last=tl.load(CU+NR).to(tl.int64)
        if (last>=0)&(last<=T):
            for t in range(last,T):
                tl.store(Out+t*OS+h*D+v,0.,v<D)
    if not valid:
        if range_ok:
            for t in range(length):
                tl.store(Out+(bos+t)*OS+h*D+v,0.,v<D)
        return
    sv=h*D*D+v[:,None]*D+k[None,:]
    state=tl.load(State+initial*ST+sv,v[:,None]<D,other=0.,
                  cache_modifier=STATE_LOAD).to(tl.float32)
    # Each V tile owns every element it writes for this head. Keep FP32
    # state in registers across candidate tokens, as in stock recurrence.
    for t in range(length):
        p=P+((bos+t)*H+h)*4*D
        q=tl.load(p+k)
        key=tl.load(p+D+k)
        value=tl.load(p+2*D+v,v<D,other=0.)
        decay=tl.load(p+3*D+k)
        beta=tl.load(Beta+(bos+t)*H+h)
        state*=decay[None,:]
        delta=(value-tl.sum(state*key[None,:],1))*beta
        state+=delta[:,None]*key[None,:]
        y=tl.sum(state*q[None,:],1)
        tl.store(Out+(bos+t)*OS+h*D+v,y,v<D)
        final=tl.load(IDX+r*IS+t).to(tl.int64)
        if (final>0)&(final<SS):
            tl.store(State+final*ST+sv,state,v[:,None]<D,
                     cache_modifier=STATE_STORE)


def try_sm80_kda_verify(x,weight,conv,raw_g,raw_beta,a_log,dt_bias,state,
                        cu_seqlens,indices,accepted,lower_bound,out=None,
                        *,v_tile=None,prep_mode=None,state_cache_mode=None):
    """Return None before any mutation if unsupported. Otherwise run both
    kernels. All tensors are local rank tensors; no new collective or slot.
    """
    if not (x.is_cuda and current_platform.is_cuda() and current_platform.is_device_capability(80)):
        return None
    if (raw_g.ndim!=4 or raw_beta.ndim!=3 or x.ndim!=2 or
            indices.ndim!=2 or accepted is None or accepted.ndim!=1 or
            cu_seqlens.ndim!=1 or lower_bound is None or dt_bias is None):
        return None
    _,t,h,d=raw_g.shape
    w=indices.shape[1]
    nr=cu_seqlens.numel()-1
    if not (raw_g.shape[0]==1 and h in (6,12,24,48,96) and d==128 and
            1<=w<=16 and nr>0 and t>0 and t<=nr*w and nr<=8 and
            x.shape==(t,3*h*d) and weight.shape==(3*h*d,4) and
            conv.ndim==3 and conv.shape[1]==3*h*d and conv.shape[2]>=w+2 and
            state.ndim==4 and state.shape[1:]==(h,d,d) and
            raw_beta.shape==(1,t,h) and raw_g.stride()[2:]==(d,1) and
            raw_beta.stride(2)==1 and x.stride(1)==1 and
            x.stride(0)>=3*h*d and raw_g.stride(1)>=h*d and raw_beta.stride(1)>=h and
            indices.shape[0]>=nr and indices.stride(1)==1 and indices.stride(0)>=w and accepted.numel()>=nr and
            cu_seqlens.is_contiguous() and indices.dtype in (torch.int32,torch.int64) and
            cu_seqlens.dtype in (torch.int32,torch.int64) and
            accepted.dtype in (torch.int32,torch.int64) and
            x.dtype==conv.dtype==torch.bfloat16 and state.dtype==torch.float32 and
            raw_g.dtype in (torch.float32,torch.bfloat16) and
            raw_beta.dtype in (torch.float32,torch.bfloat16) and
            weight.dtype==a_log.dtype==dt_bias.dtype==torch.float32 and
            a_log.is_contiguous() and a_log.numel()==h and dt_bias.is_contiguous() and
            dt_bias.numel()==h*d and state.stride()[1:]==(d*d,d,1) and
            state.stride(0)>=h*d*d and
            all(y.is_cuda and y.device==x.device for y in
                (weight,conv,raw_g,raw_beta,a_log,dt_bias,state,cu_seqlens,indices,accepted))):
        return None
    # Support the two dense inner conv-cache layouts (including padded slots).
    sd=(conv.stride(1)==1 and conv.stride(2)>=3*h*d)
    ds=(conv.stride(2)==1 and conv.stride(1)>=conv.shape[2])
    if not ((sd or ds) and conv.stride(0)>=
            (3*h*d-1)*conv.stride(1)+(conv.shape[2]-1)*conv.stride(2)+1):
        return None
    if out is None:
        out=torch.empty((1,t,h,d),dtype=x.dtype,device=x.device)
    if not (out.shape==(1,t,h,d) and out.device==x.device and
            out.dtype==x.dtype and out.stride()[2:]==(d,1) and out.stride(1)>=h*d):
        return None
    # Cache hints only. Do not change state addresses, masks, dtypes or
    # recurrence order. Keep all candidate slots for PP/spec acceptance.
    cache_mode = (os.environ.get("KIMI_SM80_KDA_STATE_CACHE", "stock")
                  if state_cache_mode is None else state_cache_mode)
    cache_hints = {"stock": ("", ""), "stream-store": ("", ".cs"),
                   "stream-rw": (".cg", ".cs")}
    if cache_mode not in cache_hints:
        raise ValueError("invalid KIMI_SM80_KDA_STATE_CACHE")
    state_load, state_store = cache_hints[cache_mode]
    if cache_mode != "stock" and os.environ.get("KIMI_SM80_FUSION_PLAN"):
        raise RuntimeError("experimental KDA state cache hints require a separate ablation")
    if v_tile is None and prep_mode is None:
        from vllm.models.kimi_k3.nvidia.ops.sm80_fusion_plan import active_plan, kda_config
        plan=active_plan(x.device)
        if plan is not None:
            config=kda_config(plan,h,w,nr,"SD" if sd else "DS")
            if config is None:
                return None
            v_tile,prep_mode=config
    bv=int(os.environ.get("KIMI_SM80_KDA_V_TILE","8")) if v_tile is None else int(v_tile)
    if bv not in (4,8,16,32):
        raise ValueError("invalid KIMI_SM80_KDA_V_TILE")
    logger.info_once("SM80 fused KDA speculative verification selected (state cache=%s).", cache_mode)
    p=torch.empty((t,h,4,d),dtype=torch.float32,device=x.device)
    b=torch.empty((t,h),dtype=torch.float32,device=x.device)
    mode=prep_mode or os.environ.get("KIMI_SM80_KDA_PREP","vector")
    if mode not in ("vector","serial"):
        raise ValueError("invalid KIMI_SM80_KDA_PREP")
    prep=_prepare_vector if mode=="vector" else _prepare
    grid=(nr,h,3) if mode=="vector" else (nr,h)
    extra={"BT":triton.next_power_of_2(w)} if mode=="vector" else {}
    prep[grid](x,weight,conv,raw_g,raw_beta,a_log,dt_bias,
        cu_seqlens,indices,accepted,p,b,t,h,w,conv.shape[0],state.shape[0],
        x.stride(0),weight.stride(0),weight.stride(1),
        conv.stride(0),conv.stride(1),conv.stride(2),raw_g.stride(1),
        raw_beta.stride(1),indices.stride(0),accepted.stride(0),
        float(lower_bound),d,num_warps=4,num_stages=1,**extra)
    _recur[(nr,h,triton.cdiv(d,bv))](p,b,state,cu_seqlens,indices,accepted,
        out,t,h,w,conv.shape[0],state.shape[0],indices.stride(0),
        accepted.stride(0),state.stride(0),out.stride(1),d,bv,nr,
        state_load,state_store,num_warps=1 if bv<=8 else 2 if bv==16 else 4,num_stages=1)
    return out
