"""Actual rank-local helper with mocked scorer/native selector; CPU only."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'overlay/vllm/v1/attention/ops/sm80_prefill_local_pair.py'
spec=importlib.util.spec_from_file_location('local_pair_zero',p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ZeroStart(unittest.TestCase):
    def exercise(self, mode, zero_start, start=0, backend='auto', width=262144,
                 wrong_score=False, skip=False):
        rows,k=2,2048
        q=torch.zeros(rows,32,128,dtype=torch.float8_e4m3fn)
        kv=(torch.empty((width+start,1),dtype=torch.float8_e4m3fn),torch.ones(width+start))
        w=torch.ones(rows,32)
        ks=torch.full((rows,),start,dtype=torch.int32)
        ke=torch.tensor([width-1+start,width+start],dtype=torch.int32)
        out=torch.full((rows,k),-1,dtype=torch.int32)
        values=torch.arange(width,dtype=torch.float32).expand(rows,-1).clone()
        events=[]; reports=[]; outcome={}
        def scorer(*args,key_reuse=False):
            events.append(('score',key_reuse))
            self.assertIs(args[3],ks); self.assertIs(args[4],ke)
            x=values.clone()
            if wrong_score and key_reuse: x.view(torch.int32)[0,0]^=1
            return x
        class Selector:
            def forward_prefill(self,s,starts,ends,dest,k):
                events.append(('select',starts is ks,ends is ke,dest is out))
                if starts is not None:
                    assert starts is ks and ends is ke
                    assert torch.equal(starts,torch.zeros_like(starts))
                for i in range(rows):
                    n=int(ends[i]); dest[i]=torch.arange(n-k,n,dtype=torch.int32)
        def forbidden(*a,**kw):
            raise AssertionError('unexpected host read, communication or subtraction')
        audit=NS(_emit=lambda tp,report:reports.append(report),
                 _gather_objects=lambda x,tp:[x]*8,
                 same_bits=lambda a,b:torch.equal(a.view(torch.int32),b.view(torch.int32)),
                 row_selection=lambda *args:([True]*rows,[False]*rows),
                 unique_sets_equal=lambda a,b,t:torch.equal(a,b))
        modules={
            'vllm.model_executor.layers.indexer_topk':NS(get_indexer_topk=lambda _:Selector()),
            'vllm.v1.attention.ops.mqa_logits_triton':NS(fp8_mqa_logits_triton=scorer),
            'vllm.v1.attention.ops.sm80_indexer_audit':audit,
            'vllm.v1.attention.ops.sm80_prefill_telemetry':NS(select_shadow=lambda *a:(False,'budget')),
        }
        tp=NS(world_size=8,all_gather=forbidden)
        def run():
            return m.run_local_pair(mode,q,kv,w,ks,ke,width,out,backend,tp,
                                    zero_start=zero_start,window_stats=outcome,
                                    audit_scope=(1,1,width) if skip else None)
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            if mode=='active' and zero_start:
                with patch.object(torch.Tensor,'__sub__',side_effect=forbidden), \
                     patch.object(torch.Tensor,'tolist',side_effect=forbidden), \
                     patch.object(audit,'_gather_objects',side_effect=forbidden):
                    handled=run()
            elif mode=='shadow' and ((zero_start and start) or wrong_score):
                with self.assertRaises(RuntimeError): run()
                if zero_start and start: self.assertEqual(events,[])
                return
            else:
                handled=run()
        if skip or width<262144 or backend=='flashinfer_gvr2':
            self.assertFalse(handled); self.assertEqual(events,[])
            self.assertTrue(bool((out==-1).all()))
        elif mode=='active':
            self.assertTrue(handled)
            self.assertEqual(events,[('score',True),('select',zero_start,zero_start,True)])
        else:
            self.assertTrue(handled)
            self.assertEqual(events,[('score',True),('score',False),
                ('select',zero_start,zero_start,False),('select',False,False,True)])
            self.assertEqual(reports[-1]['zero_start'],zero_start)
            self.assertTrue(reports[-1]['stock_returned'])
        if handled:
            self.assertTrue(torch.equal(out[1],torch.arange(width-k,width,dtype=torch.int32)))
            self.assertTrue(torch.equal(ks,torch.full_like(ks,start)))
            self.assertTrue(torch.equal(ke,torch.tensor([width-1+start,width+start],dtype=torch.int32)))

    def test_active_zero_start_no_subtraction(self):
        for backend in ('auto','persistent','per_row'):
            self.exercise('active',True,backend=backend)

    def test_generic_nonzero_start_unchanged(self): self.exercise('active',False,start=64)
    def test_shadow_original_native_reference(self): self.exercise('shadow',True)
    def test_shadow_rejects_false_metadata_proof(self): self.exercise('shadow',True,start=64)
    def test_shadow_rejects_score_mismatch(self): self.exercise('shadow',True,wrong_score=True)
    def test_short_unsupported_and_scope_bypass(self):
        self.exercise('active',True,width=32768)
        self.exercise('active',True,backend='flashinfer_gvr2')
        self.exercise('shadow',True,skip=True)


if __name__=='__main__': unittest.main()
