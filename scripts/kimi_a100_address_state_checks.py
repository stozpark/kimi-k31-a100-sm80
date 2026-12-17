#!/usr/bin/env python3
"""CPU-only symbolic source transcriptions for Kimi SM80 path audit.
No CUDA, third-party deps, or checkpoint needed for the mathematical tests.
Optional --checkpoint scans actual standard rank-2/3 MXFP4 weight/scale pairs
in safetensors (unrecognized layouts explicitly reported, not counted as pass).
"""
from __future__ import annotations
import argparse, itertools, random, json, mmap, struct
from pathlib import Path
from collections import Counter
from fractions import Fraction as F

# gptq_marlin_repack.cu: 16x64 tile, 128 words, 8 nibbles/word.
def pack_tile(kt, nt):
    out = {}
    for lane,warp in itertools.product(range(32),range(4)):
        n=nt*64+warp*16+lane//4
        k=kt*16+2*(lane%4)
        vals=[(k+off,n+nc) for nc in (0,8) for off in (0,1,8,9)]
        out[lane*4+warp]=tuple(vals[i] for i in (0,2,4,6,1,3,5,7))
    return out

def decode_word(word):
    # q<<8 then q; each dequant helper places shifted extraction first.
    return ((word[0],word[4],word[1],word[5]),
            (word[2],word[6],word[3],word[7]))

def scale_bytes(group, nt):
    # marlin_permute_scales then mxfp4_marlin_process_scales.
    p=[(group,nt*64+i+8*j) for i in range(8) for j in range(8)]
    return tuple(p[i+j] for i in range(0,64,4) for j in (0,2,1,3))

def decode_scale_regs(s):
    return tuple(s[i+j] for i in (0,4) for j in (0,2,1,3))

def check_marlin():
    count=0
    geoms=((128,128,256),(64,128,128),(128,64,128),(64,256,256))
    for tk,tn,threads in geoms:
        kb,nb=tk//16,tn//16
        bsh=nb*8; wr=kb*bsh//threads; nw=nb//4
        assert wr>0 and kb%2==0
        # nonzero global origins and group/slice strides too
        for kslice,nslice in itertools.product(range(3),range(3)):
            tiles={(ki,nj):pack_tile(ki+kslice*kb,nj+nslice*nw)
                   for ki,nj in itertools.product(range(kb),range(nw))}
            # global -> shared weight address, independent row pitch > tile width
            for t,sub,j in itertools.product(range(threads),range(wr),range(4)):
                warp,lane=divmod(t,32)
                row=t//bsh
                sh=t+row*bsh*(wr-1)+sub*bsh
                ki,within=divmod(sh,bsh)
                nj,dlane=divmod(within,32)
                assert ki==warp//nw*wr+sub and nj==warp%nw and dlane==lane
                packed=tiles[ki,nj][dlane*4+j]
                b0,b1=decode_word(packed)
                # Source fetch_scales_to_registers: s_sh_rd is int2 index;
                # each K group has N/8 scale int2s (2*s_sh_stride).
                s_sh_rd=8*(warp%nw)+lane//4
                cur_group=(wr*(warp//nw)+sub)//2
                raw_index=s_sh_rd+cur_group*(2*nb)
                g_offset,n_offset=divmod(raw_index,2*nb)
                group=kslice*(kb//2)+g_offset
                actual_nt,tc=divmod(n_offset,8)
                s=scale_bytes(group,nslice*nw+actual_nt)
                off=8*tc
                scales=decode_scale_regs(s[off:off+8])
                # Source global B tile pitch is in int4; padded global N.
                global_n=4*tn
                b_gl_stride=16*global_n//(8*4)
                global_word_int4=(kslice*kb+ki)*b_gl_stride+nslice*bsh+within
                addr_kt,addr_in_row=divmod(global_word_int4,b_gl_stride)
                addr_nt,addr_lane=divmod(addr_in_row,32)
                assert (addr_kt,addr_nt,addr_lane)==(kslice*kb+ki,nslice*nw+nj,lane)
                for frag,b in enumerate((b0,b1)):
                    for e,(k,n) in enumerate(b):
                        # NVIDIA PTX MMA B fragment, independent reference
                        rk=(kslice*kb+ki)*16+2*(lane%4)+(e%2)+8*(e//2)
                        rn=(nslice*nw+warp%nw)*64+j*16+lane//4+8*frag
                        assert (k,n)==(rk,rn)
                        assert scales[2*j+frag]==(k//32,n)
                        count+=1
            # Each tile's symbolic source coordinates form a bijection.
            for (ki,nj),tile in tiles.items():
                got=[x for word in tile.values() for x in word]
                expect=set(itertools.product(range((ki+kslice*kb)*16,(ki+kslice*kb+1)*16),
                    range((nj+nslice*nw)*64,(nj+nslice*nw+1)*64)))
                assert len(got)==len(set(got))==1024 and set(got)==expect
    return len(geoms),count

def select(scores,k):
    # unique scores: mathematical top-k (not a port of CUDA radix code).
    return sorted(range(len(scores)),key=lambda j:scores[j],reverse=True)[:k]

def check_dsa():
    rng=random.Random(20261216); rows=0; remaps=0
    for B,stride,L,N in itertools.product((16,32,64),(1,2,4),(1,9,63,64,65,149,4097),(1,2,5)):
        stride_rows=B*stride
        nblocks=(L+B-1)//B
        # physical pages are not ordered and can have holes.
        pages=rng.sample(range(1,4*nblocks+5),nblocks)
        # per-query lengths (e.g. speculative verification)
        for v in range(max(1,L-N+1),L+1):
            ks=7; ke=ks+v; K= min(2048,v)
            # compact prefill slice and native dense score row contain same IDs.
            scores=list(range(v));rng.shuffle(scores)
            native=[-float('inf')]*ks+scores+[float('inf')]*5
            ref=[i-ks for i in sorted(range(ks,ke),key=lambda i:native[i],reverse=True)[:K]]
            compact=select(scores,K)
            assert ref==compact and all(0<=i<v for i in compact)
            request_local=compact+[-1]*(min(2048,v+4)-K)
            # upstream sparse_utils remapping, candidate flat_kv_row_view.
            for i in request_local:
                got=-1 if i<0 else pages[i//B]*stride_rows+i%B
                if i<0:
                    assert got==-1
                else:
                    assert got//stride_rows==pages[i//B] and got%stride_rows==i%B
                    assert got%stride_rows<B
                remaps+=1
            assert len(set(compact))==K
            rows+=1
    # Counterexample to exact set-equivalence in cutoff ties (real arithmetic).
    score=[F(0),F(0)]; values=[F(1),F(9)]
    assert score[0]==score[1] and values[0]!=values[1]
    # Actual K=2048: persistent_topk emits all scores above pivot first,
    # then atomicAdd on equal pivot; either contender can fill final slot.
    k=2048
    strict=list(range(k-1))
    tie1,tie2=k-1,k
    order_a=(strict+[tie1,tie2])[:k]
    order_b=(strict+[tie2,tie1])[:k]
    assert len(order_a)==len(order_b)==k and set(order_a)!=set(order_b)
    # Equal MLA logits (separate from indexer score), V=0 except second tie V=1.
    assert F(int(tie2 in order_a),k)==0 and F(int(tie2 in order_b),k)==F(1,2048)
    # Noncontiguous source split path: source indices on stride1!=1 are absolute
    # whereas multipleBlocksPerRow processBins adds rowStart again.
    start=1000; selected_absolute=1004
    assert selected_absolute+start!=selected_absolute
    return rows,remaps

def f(state,x):
    # exact noncommuting recurrent map distinguishing accepted history.
    return 2*state+x+1

def states(init, xs):
    out=[]
    for x in xs:
        init=f(init,x);out.append(init)
    return out

def check_kda():
    paths=0; boundary=0
    for w,prev,next_len in itertools.product(range(2,8),range(1,6),range(1,6)):
        hist=list(range(100,100+w-1)); prev_x=list(range(10,10+prev))
        prior_state=41; old_out=states(prior_state,prev_x)
        # Source causal_conv1d spec-update stores shifted history + verified tokens.
        cache=hist[1:]+prev_x+[-99]*(5-prev)
        for a in range(1,prev+1):
            offset=a-1
            recovered=cache[offset:offset+w-1]
            assert recovered==(hist+prev_x[:a])[-(w-1):]
            assert old_out[offset]==states(prior_state,prev_x[:a])[-1]
            x2=list(range(50,50+next_len))
            # Next-step arbitrary length (including 1 after full acceptance 5).
            assert states(old_out[offset],x2)==states(prior_state,prev_x[:a]+x2)[a:]
            # If no copy, read offset; if copy, read zero from shifted history.
            copied=cache[offset:]
            assert copied[:w-1]==recovered
            paths+=1
    # Prefix-aligned mamba: running = precomputed+1, accepted end=precomputed+a.
    # Verify all positions in and across small block boundaries (incl width>=B).
    for B,c,q in itertools.product((4,8,16,32,64),range(256),range(1,6)):
        src=(c+q-1)//B
        for a in range(1,q+1):
            running=c+1; accepted_end=c+a
            aligned=accepted_end//B*B
            need=aligned>=running
            dst=aligned//B-1
            if need:
                bias=aligned-running
                assert 0<=bias<=a-1 and dst<=src
                # Same current block means boundary is the accepted endpoint.
                if src==dst: assert bias==a-1
                # Checkpoint copies source state slot bias, not a rejected slot.
                assert running+bias==aligned
            # Precopy uses accepted offset unless postprocess normalized at same block.
            off=0 if need and src==dst else a-1
            assert off==0 or 0<=off<q
            for q2 in range(1,6):
                dst2=(accepted_end+q2-1)//B
                if dst2!=src:
                    # Migrates accepted state to base slot; no prior draft contamination.
                    # dst2 is strictly beyond any accepted alignment checkpoint.
                    assert not need or dst2>dst
                boundary+=1
    return paths,boundary

# Optional local-checkpoint scanner. Only byte-addressable contiguous standard
# [...,N,K/2] U8/I8 weights and [...,N,K/32] U8/F8_E8M0 scales are certified.
def scan_checkpoint(path):
    files=sorted(Path(path).glob("*.safetensors"))
    if not files: raise SystemExit("No .safetensors in the specified directory")
    def unique(pairs):
        data = {}
        for k,v in pairs:
            if k in data:
                raise ValueError("duplicate JSON key: "+k)
            data[k]=v
        return data

    index=Path(path)/"model.safetensors.index.json"
    expected=json.loads(index.read_text(),object_pairs_hook=unique)["weight_map"] if index.exists() else {}
    meta={}
    for p in files:
        with p.open("rb") as f:
            n=struct.unpack("<Q",f.read(8))[0]
            if not 0 < n <= min(100_000_000,p.stat().st_size-8):
                raise ValueError("invalid safetensors header: "+p.name)
            h=json.loads(f.read(n),object_pairs_hook=unique)
        size=p.stat().st_size-8-n
        intervals=[]
        for name,info in h.items():
            if name=="__metadata__":continue
            if name in meta:raise ValueError("duplicate tensor name: "+name)
            lo,hi=info["data_offsets"]
            if not 0 <= lo <= hi <= size:
                raise ValueError("invalid or truncated payload: "+name)
            intervals.append((lo,hi))
            meta[name]=(p,n+8,info)
        cursor=0
        for lo,hi in sorted(intervals):
            if lo!=cursor:
                raise ValueError("noncontiguous payload: "+p.name)
            cursor=hi
        if cursor!=size:
            raise ValueError("unaccounted bytes: "+p.name)
    actual={name:fp.name for name,(fp,_,_) in meta.items()}
    indexed=bool(expected) and expected==actual and set(expected.values())=={p.name for p in files}
    paired=set()
    counts=Counter(); examples=[]; skipped=[]
    for name,(fp,base,s) in meta.items():
        if "scale" not in name.lower():
            if s["dtype"] in ("F8_E8M0","F8_E8M0FNU"):
                skipped.append(name+" [unknown scale naming]")
            continue
        sh=s["shape"]
        candidates=[name.replace("weight_scale_inv","weight"),name.replace("weight_scale_inv","weight_packed"),name.replace("weight_scale","weight_packed"),name.replace("weight_scale","weight"),name.replace(".scales",".weight")]
        if not (len(sh) in (2,3) and s["dtype"] in ("U8","I8","F8_E8M0","F8_E8M0FNU")):
            if "weight_scale" in name or s["dtype"] in ("F8_E8M0","F8_E8M0FNU"):skipped.append(name+" [unsupported dtype/shape]")
            continue
        matched=[x for x in dict.fromkeys(candidates) if x!=name and x in meta and meta[x][2]["shape"]==sh[:-1]+[sh[-1]*16] and meta[x][2]["dtype"] in ("U8","I8")]
        if len(matched)!=1:skipped.append(name);continue
        wp,wbase,w=meta[matched[0]]
        sa,sb=s["data_offsets"];wa,wb=w["data_offsets"]
        if sb<=sa or sb-sa!=__import__("math").prod(sh) or wb-wa!=16*(sb-sa):skipped.append(name);continue
        paired.add(matched[0])
        with fp.open("rb") as sf,wp.open("rb") as wf,mmap.mmap(sf.fileno(),0,access=mmap.ACCESS_READ) as sm,mmap.mmap(wf.fileno(),0,access=mmap.ACCESS_READ) as wm:
            counts["matched_tensors"]+=1;counts["scale_codes"]+=sb-sa
            for byte,label in ((b"\x00","zero_scale"),(b"\xff","nan_scale")):
                pos=base+sa
                while True:
                    pos=sm.find(byte,pos,base+sb)
                    if pos<0:break
                    counts[label]+=1
                    if label=="zero_scale":
                        idx=pos-(base+sa); start=wbase+wa+idx*16
                        if any(x&0x77 for x in wm[start:start+16]):
                            counts["zero_scale_nonzero_weight"]+=1
                            if len(examples)<20:examples.append([name,idx//sh[-1],idx%sh[-1]])
                    pos+=1
    unpaired=sorted(name for name,(_,_,info) in meta.items()
                    if name.endswith((".weight_packed",".weight")) and
                    info["dtype"] in ("U8","I8") and name not in paired)
    complete=bool(indexed and counts["scale_codes"] and not skipped and not unpaired)
    status=("NAN_CODE_FOUND" if counts["nan_scale"] else
            "ZERO_CODE_FOUND" if counts["zero_scale"] else
            "NO_EXCEPTIONS_IN_MATCHED_LAYOUTS" if complete else "INCONCLUSIVE")
    return {"status":status,"counts":dict(counts),"examples":examples,
            "index_matches":indexed,"observed_shards":len(files),
            "missing_shards":sorted(set(expected.values())-{p.name for p in files}),
            "unmatched_or_unsupported_scale_candidates":skipped,
            "unpaired_byte_weights":unpaired,
            "caution":"Only standard rank-2/3 byte-packed layouts. Confirm model config and post-load transformations separately."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--scan-only",action="store_true")
    a=p.parse_args()
    if a.scan_only:
        if not a.checkpoint:
            p.error("--scan-only needs --checkpoint")
        result=scan_checkpoint(a.checkpoint)
        print(json.dumps(result,indent=2))
        raise SystemExit({"NO_EXCEPTIONS_IN_MATCHED_LAYOUTS":0,"INCONCLUSIVE":2}.get(result["status"],1))
    print("Marlin geometries, weight+scale coordinate checks:",check_marlin())
    print("DSA causal rows, KV remaps:",check_dsa())
    print("KDA acceptance paths, prefix boundary transitions:",check_kda())
    if a.checkpoint: print(json.dumps(scan_checkpoint(a.checkpoint),indent=2))
    print("PASS for transcribed valid-input invariants; not compiled-kernel or deployment certification.")
