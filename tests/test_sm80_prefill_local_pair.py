"""CPU execution of rank-local dispatch with mock scorer/native selector."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

p=Path(__file__).resolve().parents[1]/'overlay/vllm/v1/attention/ops/sm80_prefill_local_pair.py'
spec=importlib.util.spec_from_file_location('local_pair',p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
shard_spec=importlib.util.spec_from_file_location('shard',p.with_name('sm80_prefill_shard.py'))
shard=importlib.util.module_from_spec(shard_spec)
shard_spec.loader.exec_module(shard)


class LocalPair(unittest.TestCase):
    def check(self,mode,*,width=262144,wrong_score=False,tie_mismatch=False,skip=False,meta_bad=False,invalid=False):
        rows=2; k=2048
        q=torch.zeros(rows,32,128).to(torch.float8_e4m3fn)
        # Only metadata validation uses K extent; the synthetic scorer does not read K.
        kv=(torch.empty(width,1).to(torch.float8_e4m3fn),torch.ones(width))
        w=torch.ones(rows,32); ks=torch.zeros(rows,dtype=torch.int32)
        ke=torch.tensor([width-1,width],dtype=torch.int32)
        out=torch.full((rows,k),-77,dtype=torch.int32)
        values=torch.arange(width,dtype=torch.float32).repeat(rows,1)
        if tie_mismatch: values.zero_()
        events=[]; reports=[]; outcome={}; candidate_pointer=None
        def scorer(q,kv,w,ks,ke,width,*,key_reuse=False):
            nonlocal candidate_pointer
            events.append(('score',key_reuse))
            s=values.clone()
            if key_reuse and wrong_score: s.view(torch.int32)[0,0]^=1
            if key_reuse: candidate_pointer=s.data_ptr()
            return s
        class Selector:
            def forward_prefill(self,s,starts,ends,dest,k):
                events.append(('select',dest.data_ptr()==out.data_ptr()))
                for i in range(rows):
                    n=int(ends[i])
                    if tie_mismatch:
                        dest[i]=torch.arange(k,dtype=torch.int32)+(1 if s.data_ptr()==candidate_pointer else 0)
                    else:
                        dest[i]=torch.arange(n-k,n,dtype=torch.int32)
                    if invalid and s.data_ptr()==candidate_pointer:
                        dest[i,0]=dest[i,1]
        def oracle(s,lens,ids):
            good=[]; ties=[]
            for row,n in enumerate(lens):
                actual=ids[row].long(); expected=s[row,:n].topk(k).values
                good.append(actual.unique().numel()==k and torch.equal(s[row,actual].sort(descending=True).values,expected))
                ties.append(bool((s[row,:n]>=expected[-1]).sum()>k))
            return good,ties
        def gather(x,tp):
            events.append(('gather',None))
            return [None]*8 if meta_bad else [x]*8
        def forbidden(*a,**kw):
            raise AssertionError('active path read host or communicated')
        audit=NS(_emit=lambda tp,report:reports.append(report),_gather_objects=gather,
                 same_bits=lambda a,b:torch.equal(a.view(torch.int32),b.view(torch.int32)),
                 row_selection=oracle,
                 unique_sets_equal=lambda a,b,t:all(tie or torch.equal(a[i].sort().values,b[i].sort().values) for i,tie in enumerate(t)))
        modules={
            'vllm.model_executor.layers.indexer_topk':NS(get_indexer_topk=lambda _:Selector()),
            'vllm.v1.attention.ops.mqa_logits_triton':NS(fp8_mqa_logits_triton=scorer),
            'vllm.v1.attention.ops.sm80_indexer_audit':audit,
            'vllm.v1.attention.ops.sm80_prefill_shard':shard,
            'vllm.v1.attention.ops.sm80_prefill_telemetry':NS(select_shadow=lambda *args:(False,'budget')),
        }
        tp=NS(world_size=8,all_gather=forbidden)
        args=(mode,q,kv,w,ks,ke,width,out,'auto',tp)
        opts=dict(window_stats=outcome,audit_scope=(1,1,width) if skip else None)
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            if mode=='active':
                # The mocked native selector reads CPU lengths by indexing, but the
                # actual dispatch must not call tolist/item or an audit collective.
                with patch.object(torch.Tensor,'tolist',side_effect=forbidden),patch.object(audit,'_gather_objects',side_effect=forbidden):
                    handled=m.run_local_pair(*args,**opts)
            elif wrong_score or invalid or meta_bad:
                with self.assertRaises(RuntimeError): m.run_local_pair(*args,**opts)
                if not meta_bad: self.assertEqual(reports[-1]['status'],'FAIL_PREFILL_LOCAL_PAIR')
                return
            else:
                handled=m.run_local_pair(*args,**opts)
        if skip or width<262144:
            self.assertFalse(handled); self.assertEqual(events,[])
            self.assertTrue(bool((out==-77).all()))
            self.assertEqual(outcome['route'],'stock')
        elif mode=='active':
            self.assertTrue(handled); self.assertEqual(events,[('score',True),('select',True)])
            self.assertEqual(outcome['route'],'local_pair')
        else:
            self.assertTrue(handled)
            self.assertEqual(events,[('gather',None),('score',True),('score',False),('select',False),('select',True),('select',False),('gather',None),('gather',None)])
            self.assertEqual(reports[-1]['status'],'PASS')
            self.assertTrue(reports[-1]['stock_returned'])
            if tie_mismatch:
                self.assertEqual(reports[-1]['selection_deltas_per_rank'][0]['candidate_ab']['tied_set_changed'],2)
                self.assertEqual(reports[-1]['model_quality_gate'],'NOT_EVALUATED')
        if handled:
            expect = torch.arange(k,dtype=torch.int32) if tie_mismatch else torch.arange(width-k,width,dtype=torch.int32)
            self.assertTrue(torch.equal(out[1],expect))

    def test_active_original_output_no_audit_or_host_read(self): self.check('active')
    def test_shadow_returns_stock(self): self.check('shadow')
    def test_shadow_score_mismatch(self): self.check('shadow',wrong_score=True)
    def test_shadow_valid_tied_set(self): self.check('shadow',tie_mismatch=True)
    def test_shadow_invalid_tied_set(self): self.check('shadow',tie_mismatch=True,invalid=True)
    def test_metadata_consensus(self): self.check('shadow',meta_bad=True)
    def test_scope_skip(self): self.check('shadow',skip=True)
    def test_short_context_stock(self): self.check('active',width=32768)
    def test_shape_limits(self):
        for rows,width,expected in ((1,262144,False),(2,262144,True),(2,1048576,True),
                                   (2,1048577,False),(4096,1048576,False)):
            self.assertEqual(m.eligible_shape(rows,width),expected)


if __name__=='__main__': unittest.main()
