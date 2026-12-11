#!/usr/bin/env python3
"""Single-A100 scheduling parity using the actual DSA preparation methods.

Synthetic projections/attention sink: validates query/KV/gate, cache writes,
FP8 quantization and live FP32 scorer bits, not full MLA or model throughput.
"""
import argparse
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.nvidia.ops.dsa_indexer import (
    indexer_k_norm_quant_insert, indexer_q_quant_fold_weights,
)
from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

BF = torch.bfloat16
DEV = "cuda"


def equal_bits(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, label
    a, b = a.contiguous(), b.contiguous()
    if a.dtype == torch.float32:
        a, b = a.view(torch.int32), b.view(torch.int32)
    elif a.dtype == BF:
        a, b = a.view(torch.int16), b.view(torch.int16)
    assert torch.equal(a,b), label


class Indexer:
    index_head_dim = 128
    index_num_heads = 32

    def __init__(self, rows, slots, lens, table):
        self.cache = torch.zeros((2,64,132), dtype=torch.uint8, device=DEV)
        # The native FP8 software scorer expects a FP32 scale section.
        self.cache.view(2,-1)[:,64*128:].view(torch.float32).fill_(1.)
        self.norm_w = torch.ones(128, dtype=torch.float32, device=DEV)
        self.norm_b = torch.zeros_like(self.norm_w)
        self.topk = torch.zeros((rows,2048), dtype=torch.int32, device=DEV)
        self.slots, self.lens, self.table = slots,lens,table

    def _fused_k_insert(self, k, rows):
        indexer_k_norm_quant_insert(k,self.norm_w,self.norm_b,1e-6,
                                   self.slots,self.cache,self.topk,rows)

    def score(self, hidden, q, w, k):
        assert k is None
        q8, weights = indexer_q_quant_fold_weights(q,w,1.0,32)
        scores = fp8_paged_mqa_logits_triton(
            q8.unsqueeze(0),self.cache,weights,self.lens,self.table,128)
        live = torch.arange(128,device=DEV)[None,:] < self.lens.reshape(-1,1)
        # Outside live lengths are deliberately undefined by the scorer.
        self.readout = (q8.view(torch.uint8),weights,
                        scores.masked_fill(~live,float("-inf")),self.topk.clone())


class AttentionSink:
    def __init__(self, indexer):
        self.indexer = indexer
        self.impl = SimpleNamespace(record_logical_topk_ready=lambda: None)

    def __call__(self, q, kv, kpe, output_shape):
        return (q.clone(),kv.clone(),kpe.clone(),*self.indexer.readout)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output = fn()
    return graph,output


def case(rows):
    # TP8 target-style dimensions; no model checkpoint or TP collective.
    hidden_size,qr,kr,rope,heads,qk,v = 7168,1536,512,64,12,192,128
    x = torch.randn(rows,hidden_size,device=DEV,dtype=BF)*.125
    iw = torch.randn(qr+kr+rope+128+32,hidden_size,device=DEV,dtype=BF)*.02
    qw = torch.randn(heads*qk+32*128,qr,device=DEV,dtype=BF)*.02
    gw = torch.randn(heads*v,hidden_size,device=DEV,dtype=BF)*.02
    slots = torch.arange(rows,device=DEV,dtype=torch.int64)+64
    lens = torch.arange(rows,device=DEV,dtype=torch.int32)[None,:]+65
    table = torch.tensor([[0,1]],device=DEV,dtype=torch.int32)
    def make():
        indexer = Indexer(rows,slots,lens,table)
        return SimpleNamespace(
            _packed=[iw,qw], q_lora_rank=qr, kv_lora_rank=kr, qk_rope_head_dim=rope,
            num_local_heads=heads,qk_head_dim=qk,v_head_dim=v,
            q_a_layernorm=torch.nn.RMSNorm(qr,eps=1e-6,device=DEV,dtype=BF),
            kv_a_layernorm=torch.nn.RMSNorm(kr,eps=1e-6,device=DEV,dtype=BF),
            dsa_indexer=indexer,mla_attn=SimpleNamespace(mla_attn=AttentionSink(indexer)),
            g_proj=lambda y:(F.linear(y,gw),None),
            aux_stream=torch.cuda.Stream(),
            _gate_events=(torch.cuda.Event(),torch.cuda.Event()),
        )
    old,new=make(),make()
    def stock():
        return (*KimiK3DSAAttention._fused_attention_sm80_bf16(old,x),old.g_proj(x)[0])
    def overlap():
        y,gate=KimiK3DSAAttention._sm80_prep_overlap(new,x)
        return (*y,gate)
    def compare(a,b,label):
        for i,(u,w) in enumerate(zip(a,b)):
            equal_bits(u,w,f"{label}/tensor{i}")
        equal_bits(old.dsa_indexer.cache,new.dsa_indexer.cache,label+"/cache")
        assert (new.dsa_indexer.topk == -1).all().item()
    compare(stock(),overlap(),"eager")
    g0,y0=capture(stock)
    g1,y1=capture(overlap)
    for iteration in range(8):
        x.copy_(torch.randn_like(x)*.125)
        slots.copy_(torch.arange(rows,device=DEV,dtype=torch.int64)+64+(iteration%2)*16)
        if iteration%3 == 1:
            slots[-1] = -1
        lens.copy_(torch.arange(rows,device=DEV,dtype=torch.int32)[None,:]+65+(iteration%2)*16)
        old.dsa_indexer.topk.fill_(99);new.dsa_indexer.topk.fill_(99)
        g0.replay();g1.replay()
        compare(y0,y1,f"graph/{iteration}")
    print(dict(check="dsa_prep_overlap_bits",rows=rows,ok=True),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,nargs="+",default=[1,3,5,8])
    a=p.parse_args()
    assert torch.cuda.get_device_capability()==(8,0)
    torch.manual_seed(2027)
    with torch.inference_mode():
        for rows in a.rows:
            assert 1<=rows<=8
            case(rows)
    print(dict(component_gate="PASS_DSA_PREP_BITS",deployment_gate="PENDING_REAL_TP8_MODEL"),flush=True)


if __name__=="__main__":
    main()
