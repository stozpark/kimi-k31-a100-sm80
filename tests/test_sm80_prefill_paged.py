"""CPU tests of actual paged dispatch with mocked GPU kernels."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

p = Path(__file__).resolve().parents[1] / 'overlay/vllm/v1/attention/ops/sm80_prefill_paged.py'
spec = importlib.util.spec_from_file_location('paged', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
K, WIDTH, PAGE = 2048, 4096, 64


def cache_fixture():
    raw = torch.zeros((7, PAGE*132+64),dtype=torch.uint8)
    payload = raw[:,:PAGE*132]
    for i in range(7):
        payload[i,:PAGE*128] = (torch.arange(PAGE*128,dtype=torch.int32)+i*17).to(torch.uint8)
        scale = torch.arange(PAGE,dtype=torch.float32)+i*100
        payload[i,PAGE*128:] = scale.view(torch.uint8)
    return payload.reshape(7,PAGE,132)


def oracle(scores, lengths, ids):
    valid,ties = [],[]
    for i,n in enumerate(lengths):
        s = scores[i,:n]
        actual = ids[i,ids[i]>=0].long()
        expected = s.topk(min(n,K)).values
        ok = (actual.numel()==min(n,K) and actual.unique().numel()==actual.numel()
              and bool((actual<n).all()) and not bool(torch.isnan(s).any()))
        valid.append(ok and torch.equal(s[actual].sort(descending=True).values,expected))
        ties.append(n>K and bool((s>=expected[-1]).sum()>K))
    return valid,ties


class Paged(unittest.TestCase):
    def test_gather_staleness(self):
        for skip in (False,True):
            for stale in (False,True):
                self.assertEqual(m.needs_gather(skip,stale),not skip or stale)

    def test_address_equivalence_padded_pages(self):
        cache = cache_fixture()
        table = [4,1,6,0]
        # Native gather copies the contiguous page key/scale sections.
        dense_k = torch.cat([cache[p].reshape(-1)[:PAGE*128].reshape(PAGE,128) for p in table])
        dense_s = torch.cat([cache[p].reshape(-1)[PAGE*128:].view(torch.float32) for p in table])
        # Direct address calculation includes padded physical page stride.
        raw = torch.as_strided(cache,(7*cache.stride(0),),(1,))
        for t in range(201):
            base = table[t//PAGE]*cache.stride(0)
            off = t%PAGE
            self.assertTrue(torch.equal(raw[base+off*128:base+(off+1)*128],dense_k[t]))
            at = base+PAGE*128+off*4
            self.assertTrue(torch.equal(raw[at:at+4].view(torch.float32),dense_s[t:t+1]))

    def test_valid_and_padding(self):
        cache = cache_fixture()
        table = torch.tensor([[4,1,6,0,-1,999]],dtype=torch.int32)
        self.assertTrue(m.valid_metadata(cache,table,torch.tensor([0,201],dtype=torch.int32),
                        torch.zeros(3,dtype=torch.int32),torch.tensor([0,199,201],dtype=torch.int32),256,256))

    def test_invalid_live_mapping(self):
        cache = cache_fixture()
        cu = torch.tensor([0,201],dtype=torch.int32)
        ks = torch.zeros(2,dtype=torch.int32)
        ke = torch.tensor([200,201],dtype=torch.int32)
        for pages in ([4,1,6],[4,1,6,-1],[4,1,6,7]):
            with self.assertRaises(RuntimeError):
                m.valid_metadata(cache,torch.tensor([pages],dtype=torch.int32),cu,ks,ke,256,256)
        with self.assertRaises(RuntimeError):
            m.valid_metadata(cache,torch.tensor([[4,1,6,0]],dtype=torch.int32),cu,ks,ke,256,200)
        with self.assertRaises(RuntimeError):
            m.valid_metadata(cache,torch.tensor([[4,1,6,0]],dtype=torch.int32),cu,ks,ke+1,256,256)

    def test_unsupported_layout(self):
        cache = cache_fixture()
        cu = torch.tensor([0,201],dtype=torch.int32)
        ks = torch.zeros(1,dtype=torch.int32)
        ke = torch.tensor([201],dtype=torch.int32)
        table = torch.zeros((1,8),dtype=torch.int32)[:,::2]
        self.assertFalse(m.valid_metadata(cache,table,cu,ks,ke,256,256))
        self.assertFalse(m.valid_metadata(cache[:,:,:131],table.contiguous(),cu,ks,ke,256,256))

    def case(self,mode,*,tie=False,late_bad=False,wrong_score=False,unflagged=False,unsupported=False):
        rows = 5
        q = torch.zeros(rows,32,128).to(torch.float8_e4m3fn)
        cache = torch.zeros(64,PAGE,132,dtype=torch.uint8)
        table = torch.arange(64,dtype=torch.int32)[None,:]
        cu = torch.tensor([0,WIDTH],dtype=torch.int32)
        ks = torch.zeros(rows,dtype=torch.int32)
        ke = torch.full((rows,),WIDTH,dtype=torch.int32)
        weights = torch.zeros(rows,32)
        weights[:,0] = torch.arange(rows)
        out = torch.full((rows,K),-77,dtype=torch.int32)
        scores = torch.arange(WIDTH,dtype=torch.float32).repeat(rows,1)
        if tie:
            scores[-1].zero_()
        events = []
        def gather():
            events.append('gather')
            return (None,None)
        def dense(q,kv,w,ks,ke,width):
            events.append('stock')
            return scores[w[:,0].long()].clone()
        def paged(q,cache,w,lens,table,width):
            events.append('paged')
            s = scores[w[:,0].long()].clone()
            if wrong_score:
                s.view(torch.int32)[0,1] ^= 1
            return s
        class Selector:
            def forward_prefill(self,s,starts,ends,ids,k):
                ids.copy_(s.topk(k,dim=1).indices.to(torch.int32))
                for i in range(len(s)):
                    if not bool(s[i].any()):
                        ids[i] = (torch.arange(k,dtype=torch.int32) if events[-1]=='paged'
                                  else torch.arange(WIDTH-k,WIDTH,dtype=torch.int32))
        def certify(s,lens,ids):
            v,t = oracle(s,lens.tolist(),ids)
            flags = torch.tensor([not a or b for a,b in zip(v,t)])
            if late_bad and len(s)==1:
                flags[0] = True
            return torch.zeros_like(flags) if unflagged else flags
        modules = {
            'vllm.model_executor.layers.indexer_topk': types.SimpleNamespace(get_indexer_topk=lambda _: Selector()),
            'vllm.v1.attention.ops.mqa_logits_triton': types.SimpleNamespace(fp8_mqa_logits_triton=dense),
            'vllm.v1.attention.ops.sm80_prefill_shard': types.SimpleNamespace(certify=certify),
            'vllm.v1.attention.ops.sm80_indexer_audit': types.SimpleNamespace(row_selection=oracle,same_bits=lambda a,b: torch.equal(a.view(torch.int32),b.view(torch.int32))),
            'vllm.logger': types.SimpleNamespace(init_logger=lambda _: types.SimpleNamespace(info=lambda *a: None)),
        }
        args = (mode,q,cache,weights,table,cu,ks,ke,WIDTH,WIDTH,2,out,'bad' if unsupported else 'auto',gather)
        with patch.dict(sys.modules,modules),patch.object(m,'paged_scores',side_effect=paged),patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            if wrong_score or unflagged:
                with self.assertRaisesRegex(RuntimeError,'shadow mismatch'):
                    m.run_chunk(*args)
                self.assertTrue(bool((out==-77).all()))
                return
            handled = m.run_chunk(*args)
        if unsupported or (mode=='guarded' and (tie or late_bad)):
            self.assertFalse(handled)
            self.assertTrue(bool((out==-77).all()))
            self.assertNotIn('gather',events)
            return
        self.assertTrue(handled)
        self.assertEqual(events.count('paged'),3)
        self.assertEqual(events.count('gather'),int(mode=='shadow'))
        self.assertEqual(events.count('stock'),3*int(mode=='shadow'))
        expected = scores.topk(K,dim=1).indices.to(torch.int32)
        if tie:
            expected[-1] = torch.arange(WIDTH-K,WIDTH,dtype=torch.int32)
        self.assertTrue(torch.equal(out,expected))

    def test_unqualified_owner_bypasses_before_dispatch(self):
        self.assertFalse(m.run_chunk('guarded', *([None]*13), row_scratch=object()))

    def test_guarded_skips_gather(self):
        self.case('guarded')

    def test_late_rejection_is_atomic(self):
        self.case('guarded',late_bad=True)

    def test_guarded_tie_falls_back(self):
        self.case('guarded',tie=True)

    def test_shadow_returns_stock_tie(self):
        self.case('shadow',tie=True)

    def test_shadow_rejects_one_bit(self):
        self.case('shadow',wrong_score=True)

    def test_shadow_rejects_unprotected_tie(self):
        self.case('shadow',tie=True,unflagged=True)

    def test_unsupported_no_work(self):
        self.case('guarded',unsupported=True)


if __name__=='__main__':
    unittest.main()
