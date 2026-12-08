#!/usr/bin/env python3
"""SM80 dual-fusion component parity and CUDA graph benchmark.

Run inside the patched image on a dedicated A100. Fail hard on parity or
kernel errors. Output component timings, not model throughput claims.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig, MoEActivation, apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.experts.sm80_mxfp4_fused import try_fused_mxfp4, try_marlin_situ_qdq
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.kimi_k3.nvidia.ops.sm80_kda_verify import try_sm80_kda_verify
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
from vllm.models.kimi_k3.nvidia.ops.sm80_fusion_plan import fingerprint

DEV="cuda"
BF=torch.bfloat16

def graph_us(fns):
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    unroll=max(1,min(8,64//len(fns)))
    with torch.cuda.graph(graph):
        for _ in range(unroll):
            for fn in fns:
                fn()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(5):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/(10*unroll*len(fns)))
    return statistics.median(samples)

def unpack(raw,s):
    # Independent of Marlin's physical permutation.
    lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],
                     device=raw.device,dtype=torch.float32)
    codes=torch.stack((raw&15,raw>>4),-1).reshape(*raw.shape[:-1],raw.shape[-1]*2)
    return (lut[codes.long()]*torch.exp2(s.float()-127).repeat_interleave(32,-1)).to(BF)

def qdq_reference(x):
    # CPU float8 cast is independent of the SM80 Triton software codec.
    original=x.device
    shape=x.shape
    y=x.float().cpu().reshape(-1,32)
    exponent=(y.abs().amax(-1,keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)/448).log2().ceil().clamp(-127,127)
    scale=torch.exp2(exponent)
    q=(y*torch.exp2(-exponent)).clamp(-448,448).to(torch.float8_e4m3fn)
    return (q.float()*scale).to(BF).reshape(shape).to(original)

def close_moe(got,ref):
    assert torch.isfinite(got).all().item()
    error=(got.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-6)
    assert error.item()<.035, f"MoE relative error {error.item():.5f}"
    torch.testing.assert_close(got.float(),ref.float(),rtol=.08,atol=.025)
    return error.item()


def epilogue_case(rows,n):
    x=torch.randn(rows,2*n,device=DEV,dtype=BF)
    # Include saturation, zeros and small inputs; scale varies by block.
    x[0].zero_()
    if rows>1:
        x[1]*=16
    if rows>2:
        x[2]*=1e-3
    out1=torch.empty((rows,n),device=DEV,dtype=BF)
    out2=torch.empty_like(out1)
    cfg=ApplyMoEActivationConfig(activation_situ_beta=4.,activation_situ_linear_beta=25.)
    def stock():
        apply_moe_activation(MoEActivation.SITU,out1,x,activation_config=cfg)
        mxfp8_e4m3_quant_dequant(out1,out=out1)
        return out1
    def fast():
        assert try_marlin_situ_qdq(x,out2,4.,25.)
        return out2
    ref=stock().clone()
    y=fast()
    close_moe(y,ref)
    old=graph_us([stock])
    new=graph_us([fast])
    return dict(op="marlin_situ_qdq",rows=rows,n=n,stock_us=old,fast_us=new,
                speedup=old/new,max_relative_error=close_moe(y,ref))

def moe_ref(x,raw1,raw2,s1,s2,ids,scores,emap,beta,linear,qdq):
    m,k=x.shape
    y=torch.zeros((m,k),device=DEV,dtype=torch.float32)
    for i in range(m):
        for j in range(ids.shape[1]):
            e=int(ids[i,j].item())
            if emap is not None:
                e=int(emap[e].item()) if 0<=e<emap.numel() else -1
            if not 0<=e<raw1.shape[0]:
                continue
            g,u=F.linear(x[i:i+1].float(),unpack(raw1[e],s1[e]).float()).to(BF).float().chunk(2,-1)
            z=(beta*torch.tanh(g/beta)*g.sigmoid()*(linear*torch.tanh(u/linear))).to(BF)
            if qdq:
                z=qdq_reference(z)
            d=F.linear(z.float(),unpack(raw2[e],s2[e]).float()).to(BF)
            y[i]+=(d.float()*scores[i,j].to(BF).float()).to(BF).float().squeeze(0)
    return y.to(BF)

def moe_case(k,n,m,qdq,configs,e,ge,r,moe_mode):
    raw1=torch.randint(0,256,(e,2*n,k//2),device=DEV,dtype=torch.uint8)
    raw2=torch.randint(0,256,(e,k,n//2),device=DEV,dtype=torch.uint8)
    # Normalized synthetic weights avoid overflow through the SiTU path.
    ex1=127-round(math.log2(math.sqrt(k)*4))
    ex2=127-round(math.log2(math.sqrt(n)*4))
    s1=torch.randint(ex1-1,ex1+2,(e,2*n,k//32),device=DEV,dtype=torch.uint8)
    s2=torch.randint(ex2-1,ex2+2,(e,k,n//32),device=DEV,dtype=torch.uint8)
    w1,w2,p1,p2,_,_=prepare_moe_mxfp4_layer_for_marlin(
        SimpleNamespace(params_dtype=BF),raw1,raw2,s1,s2,None,None)
    x=torch.randn(m,k,device=DEV,dtype=BF)*.25
    if qdq:
        expected=qdq_reference(x)
        x=mxfp8_e4m3_quant_dequant(x)
        torch.testing.assert_close(x,expected,rtol=0,atol=0)
    beta,linear=4.,25.
    config=ApplyMoEActivationConfig(activation_situ_beta=beta,activation_situ_linear_beta=linear)
    scores=torch.rand(m,r,device=DEV,dtype=torch.float32)
    scores/=scores.sum(-1,keepdim=True)
    bytes_per_expert=sum(w[0].numel()*w.element_size() for w in (w1,w2,p1,p2))
    num_rotations=max(4,min(math.ceil(96*2**20/(max(1,r//2)*bytes_per_expert)),
                            max(1,e//r)))
    ids_list=[torch.stack([(torch.arange(r,device=DEV)+(i*3+j*r))%e for i in range(m)]).int().contiguous()
              for j in range(num_rotations)]
    # Simulate TP-local and EP-local mappings separately.
    emap=None
    ep_ids=None
    if moe_mode!="tp":
        emap=torch.arange(ge,device=DEV,dtype=torch.int32)
        emap[e:]=-1
        ep_ids=ids_list[0].clone()
        ep_ids[:,1::2]+=e
    def act(activation,output,input,**kw):
        apply_moe_activation(activation,output,input,activation_config=config,**kw)
        if qdq:
            mxfp8_e4m3_quant_dequant(output,out=output)
    workspace=get_marlin_workspace(x.device)
    def stock(ids,emap=None,weights=None):
        a,b,c,d=(w1,w2,p1,p2) if weights is None else weights
        return fused_marlin_moe(x,a,b,None,None,c,d,scores,ids,
                scalar_types.float4_e2m1f.id,global_num_experts=a.shape[0] if emap is None else emap.numel(),
                activation=MoEActivation.SITU,activation_func=act,expert_map=emap,workspace=workspace)
    def fast(ids,c,emap=None,weights=None):
        wv=(w1,w2,p1,p2) if weights is None else weights
        out=torch.empty_like(x)
        assert try_fused_mxfp4(x,*wv,ids,scores,emap,out,beta,linear,qdq,config=c)
        return out
    refs=[]
    if moe_mode!='ep':
        refs.append((ids_list[0],None))
    if moe_mode!='tp':
        refs.append((ep_ids,emap))
    truth=[moe_ref(x,raw1,raw2,s1,s2,ids,scores,mp,beta,linear,qdq) for ids,mp in refs]
    stock_out=[stock(ids,mp) for ids,mp in refs]
    for a,b in zip(stock_out,truth):
        close_moe(a,b)
    # Rotate over disjoint packed weight allocations. Reusing only the
    # 64 small synthetic experts can fit entirely inside A100's 40MB L2.
    # Guarantee >=96 MiB of unique selected weight bytes even in the EP arm.
    bank_local=set(int(v) for ids in ids_list for v in ids[:,::2].flatten().tolist())
    banks=max(1,math.ceil(96*2**20/(len(bank_local)*bytes_per_expert)))
    # Separate allocations, not a larger fake expert table: otherwise the
    # cold benchmark changes Marlin's alignment workload/global expert count.
    wsets=[(w1,w2,p1,p2)]
    for _ in range(banks-1):
        wsets.append((w1.clone(),w2.clone(),
                     p1.view(torch.uint8).clone().view(p1.dtype),
                     p2.view(torch.uint8).clone().view(p2.dtype)))
    arms=[]
    if moe_mode!="ep":
        arms.append(("tp",[ids_list[0]],None,ids_list))
    if moe_mode!="tp":
        ep_list=[ids.clone() for ids in ids_list]
        for ids in ep_list:
            ids[:,1::2]+=e
        arms.append(("ep",[ep_ids],emap,ep_list))
    baseline={}
    for mode,hot,mp,cold in arms:
        baseline[mode]=(graph_us([lambda ids=ids,mp=mp:stock(ids,mp) for ids in hot]),
            graph_us([lambda ids=ids,mp=mp,ws=ws:stock(ids,mp,ws)
                      for ws in wsets for ids in cold]))
    records=[]
    for c in configs:
        if k%c[0] or n%c[0] or (qdq and c[0]<32):
            continue
        errors=[]
        for (ids,mp),a,b in zip(refs,stock_out,truth):
            z=fast(ids,c,mp)
            errors.append(max(close_moe(z,a),close_moe(z,b)))
        for mode,hot,mp,cold in arms:
            # Also check the final independent weight bank.
            cold_ref=stock(cold[-1],mp,wsets[-1])
            cold_out=fast(cold[-1],c,mp,wsets[-1])
            errors.append(close_moe(cold_out,cold_ref))
            hu=graph_us([lambda ids=ids,c=c,mp=mp:fast(ids,c,mp) for ids in hot])
            cu=graph_us([lambda ids=ids,c=c,mp=mp,ws=ws:fast(ids,c,mp,ws)
                         for ws in wsets for ids in cold])
            bh,bc=baseline[mode]
            records.append(dict(op="moe",mode=mode,m=m,k=k,n=n,qdq=qdq,config=c,
                                experts=e,global_experts=e if mp is None else ge,topk=r,
                                stock_us=bc,fast_us=cu,speedup=min(bh/hu,bc/cu),
                                stock_hot_us=bh,fast_hot_us=hu,hot_speedup=bh/hu,
                                cold_speedup=bc/cu,cold_min_bytes=banks*len(bank_local)*bytes_per_expert,
                                max_relative_error=max(errors)))
    return records


def kda_reference(ar,conv,state,indices,weight,a_log,dt_bias):
    # Independent PyTorch recurrence/conv reference. No calls to either
    # production recurrent kernel. Supports trailing graph padding.
    x,g,b,cu,acc=ar
    _,t,h,d=g.shape
    out=torch.zeros((1,t,h,d),device=x.device,dtype=BF)
    for i in range(cu.numel()-1):
        bos,end=int(cu[i]),int(cu[i+1])
        accepted=int(acc[i])
        if bos==end or not 1<=accepted<=indices.shape[1]:
            continue
        ci,si=int(indices[i,0]),int(indices[i,accepted-1])
        if not (0<ci<conv.shape[0] and 0<si<state.shape[0]):
            continue
        history=conv[ci,:,accepted-1:accepted+2].float().clone()
        s=state[si].float().clone()
        conv[ci,:,:2]=history[:,1:].to(BF)
        for j in range(bos,end):
            current=x[j].float()
            window=torch.cat((history,current[:,None]),dim=-1)
            z=(window*weight).sum(-1)
            z=F.silu(z).to(BF).float().view(3,h,d)
            q,k,v=z.unbind(0)
            q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()*d**-.5
            k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
            decay=(-5.*(a_log.exp()[:,None]*(g[0,j].float()+dt_bias.view(h,d))).sigmoid()).exp()
            s=s*decay[:,None,:]
            delta=(v-(s*k[:,None,:]).sum(-1))*b[0,j].float().sigmoid()[:,None]
            s=s+delta[:,:,None]*k[:,None,:]
            out[0,j]=(s*q[:,None,:]).sum(-1).to(BF)
            dest=int(indices[i,j-bos])
            if 0<dest<state.shape[0]:
                state[dest]=s
            conv[ci,:,j-bos+2]=x[j]
            history=window[:,1:]
    return out

def graph_replay_parity(full,short,conv0,seed,idx,weight,a,dt,bv,mode):
    # Change acceptance counts, valid lengths, and live request slots AFTER
    # graph capture. Test against an independent FP32 recurrence each replay.
    fixed=[v.clone() for v in full]
    ii=idx.clone()
    cv,st=conv0.clone(),seed.clone()
    def call():
        x,g,b,cu,acc=fixed
        return try_sm80_kda_verify(x,weight,cv,g,b,a,dt,st,cu,ii,acc,-5.,
                                  v_tile=bv,prep_mode=mode)
    assert call() is not None
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=call()
    cv.copy_(conv0);st.copy_(seed)
    rc,rs=conv0.clone(),seed.clone()
    for ar,pad_last in ((full,False),(short,False),(full,True),(full,False)):
        x,g,b,cu,acc=ar
        for dst,src in zip(fixed[:3],(x,g,b)):
            dst.zero_()
            if dst.ndim==2:
                dst[:src.shape[0]].copy_(src)
            else:
                dst[:,:src.shape[1]].copy_(src)
        fixed[3].copy_(cu)
        fixed[4].copy_(acc)
        ii.copy_(idx)
        if pad_last:
            fixed[3][-1].copy_(fixed[3][-2])
            ii[-1].zero_()
            fixed[4][-1]=1
        # Same physical allocations; metadata changes, not recompilation.
        expected=kda_reference(fixed,rc,rs,ii,weight,a,dt)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y,expected,rtol=.03,atol=.004)
        torch.testing.assert_close(cv,rc,rtol=0,atol=0)
        torch.testing.assert_close(st,rs,rtol=.03,atol=.003)
        end=int(fixed[3][-1])
        assert (y[:,end:]==0).all().item()

def make_conv(slots,dim,width,layout):
    if layout=="SD":
        return torch.randn(slots,width,dim,device=DEV,dtype=BF).transpose(1,2)*.125
    return torch.randn(slots,dim,width,device=DEV,dtype=BF)*.125

def kda_case(h,width,nr,layout,bvs,prep_modes):
    d=128
    slots=nr*width+2
    conv0=make_conv(slots,3*h*d,width+2,layout)
    # Clone with preserved dense inner permutation for SD/DS.
    seed=torch.randn(slots,h,d,d,device=DEV,dtype=torch.float32)*.05
    weight=torch.randn(3*h*d,4,device=DEV,dtype=torch.float32)*.2
    a=torch.randn(h,device=DEV,dtype=torch.float32)*.15
    dt=torch.randn(h*d,device=DEV,dtype=torch.float32)*.1
    idx=torch.arange(1,nr*width+1,device=DEV,dtype=torch.int32).view(nr,width)
    def args(lengths,accept):
        t=sum(lengths)
        x=torch.randn(t,3*h*d,device=DEV,dtype=BF)*.25
        g=torch.randn(1,t,h,d,device=DEV,dtype=BF)*.25
        b=torch.randn(1,t,h,device=DEV,dtype=BF)
        cu=torch.tensor([0,*itertools.accumulate(lengths)],device=DEV,dtype=torch.int32)
        acc=torch.tensor(accept,device=DEV,dtype=torch.int32)
        return x,g,b,cu,acc
    full=args([width]*nr,[width if i%2 else 1 for i in range(nr)])
    # Previous step may accept more tokens than current verify length.
    short=args([max(1,width-i-1) for i in range(nr)],[max(1,width-i) for i in range(nr)])
    def stock(args,c,s):
        x,g,b,cu,acc=args
        z=causal_conv1d_update(x,c,weight,None,activation="silu",
                 conv_state_indices=idx[:,0],num_accepted_tokens=acc,
                 query_start_loc=cu,max_query_len=width,out=torch.empty_like(x))
        q,k,v=[t.view(1,x.shape[0],h,d) for t in z.split(h*d,-1)]
        return fused_recurrent_kda(q=q,k=k,v=v,raw_g=g,raw_beta=b,
                 A_log=a,dt_bias=dt,lower_bound=-5.,initial_state=s,
                 cu_seqlens=cu,ssm_state_indices=idx,num_accepted_tokens=acc)[0]
    def fast(args,c,s,bv,mode,ii=idx):
        x,g,b,cu,acc=args
        y=try_sm80_kda_verify(x,weight,c,g,b,a,dt,s,cu,ii,acc,-5.,v_tile=bv,prep_mode=mode)
        assert y is not None
        return y
    records=[]
    for bv,mode in itertools.product(bvs,prep_modes):
        c1,c2,cr=conv0.clone(),conv0.clone(),conv0.clone()
        s1,s2,sr=seed.clone(),seed.clone(),seed.clone()
        for ar in (full,short,full):
            z=stock(ar,c1,s1)
            y=fast(ar,c2,s2,bv,mode)
            ref=kda_reference(ar,cr,sr,idx,weight,a,dt)
            torch.testing.assert_close(y,z,rtol=.03,atol=.004)
            torch.testing.assert_close(y,ref,rtol=.03,atol=.004)
            torch.testing.assert_close(c2,c1,rtol=0,atol=0)
            torch.testing.assert_close(c2,cr,rtol=0,atol=0)
            torch.testing.assert_close(s2,s1,rtol=.03,atol=.003)
            torch.testing.assert_close(s2,sr,rtol=.03,atol=.003)
        graph_replay_parity(full,short,conv0,seed,idx,weight,a,dt,bv,mode)
        # An invalid initial slot may not read or mutate either cache.
        bad=idx.clone()
        bad[0,:]=-1
        bad[-1,:]=slots+1
        if nr==1:
            bad[0,:]=slots+1
        cb,sb=conv0.clone(),seed.clone()
        out=fast(full,cb,sb,bv,mode,bad)
        if nr<=2:
            assert (out==0).all().item()
            torch.testing.assert_close(cb,conv0,rtol=0,atol=0)
            torch.testing.assert_close(sb,seed,rtol=0,atol=0)
        # Fresh identical caches for each latency arm.
        c1,c2=conv0.clone(),conv0.clone()
        s1,s2=seed.clone(),seed.clone()
        old=graph_us([lambda:stock(full,c1,s1)])
        new=graph_us([lambda:fast(full,c2,s2,bv,mode)])
        records.append(dict(op="kda",heads=h,width=width,requests=nr,layout=layout,
                            v_tile=bv,prep_mode=mode,stock_us=old,fast_us=new,speedup=old/new))
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op",choices=["all","moe","kda"],default="all")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--full-sweep",action="store_true")
    p.add_argument("--rows",type=int,nargs="+",default=[1,4,5,6,8])
    p.add_argument("--moe-mode",choices=["tp","ep","both"],default="both")
    p.add_argument("--experts",type=int,default=64,help="actual local expert count")
    p.add_argument("--global-experts",type=int,help="EP global count; default 2*experts")
    p.add_argument("--topk",type=int,default=16)
    p.add_argument("--heads",type=int,nargs="+",default=[6,12])
    p.add_argument("--widths",type=int,nargs="+",default=[4,5,6,8])
    p.add_argument("--shapes",nargs="+",default=["512x256","1536x256","2048x256","2048x512"],
                   help="KxN (local latent/input and padded expert width)")
    p.add_argument("--out",default="reports/dual-fusion.json")
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    assert (torch.version.cuda or "").startswith("13.")
    ge=a.global_experts or 2*a.experts
    if not (1<=a.topk<=32 and a.topk<=a.experts and (a.moe_mode=="tp" or ge>=2*a.experts)):
        p.error("require topk<=local experts and EP global count>=2*local experts")
    torch.manual_seed(2718)
    torch.backends.cuda.matmul.allow_tf32=False
    results=[]
    if a.op in ("all","moe"):
        shapes=[tuple(map(int,x.lower().split("x"))) for x in a.shapes]
        if a.quick:
            shapes=shapes[:1]
        configs=([(32,64,2)] if a.quick else
                 list(itertools.product((16,32,64),(32,64,128),(1,2,4,8,16))) if a.full_sweep else
                 [(32,64,1),(32,64,2),(32,64,4),(32,64,8),(32,32,2),
                  (32,128,2),(64,64,2),(16,64,2)])
        for n in sorted({n for _,n in shapes}):
            for rows in [16,80] if a.quick else sorted({m*a.topk for m in a.rows}):
                if rows<=256 and n%32==0:
                    results.append(epilogue_case(rows,n))
        for (k,n),m,qdq in itertools.product(shapes,[1,5] if a.quick else a.rows,[False,True]):
            results+=moe_case(k,n,m,qdq,configs,a.experts,ge,a.topk,a.moe_mode)
            print("MoE",k,n,m,qdq,"passed",flush=True)
    if a.op in ("all","kda"):
        cases=itertools.product(a.heads,[5] if a.quick else a.widths,[1,2],["SD","DS"])
        for h,w,r,layout in cases:
            results+=kda_case(h,w,r,layout,[8] if a.quick else [4,8,16,32],
                              ['vector'] if a.quick else ['vector','serial'])
            print("KDA",h,w,r,layout,"passed",flush=True)
    output=Path(a.out);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(schema=2,status="component_checks_passed",runtime=fingerprint(),
          gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__,
          warning="Synthetic per-component CUDA graph times only; full-model parity and C1 TPOT required.",
          results=results),indent=2))
    print(output)
if __name__=="__main__":
    with torch.inference_mode():
        main()
