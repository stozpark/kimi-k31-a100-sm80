"""CPU execution of the compact controller with a simulated GPU emitter."""
import unittest

import torch

from vllm.v1.attention.ops.sm80_prefill_compact import (
    audit_emission, compact_status, compact_stream_topk,
)
from vllm.v1.attention.ops.sm80_prefill_stream import pack_reference, stream_topk


class Fixture:
    def __init__(self, scores, lengths, fault=None):
        self.scores = scores.contiguous()
        self.lengths = torch.tensor(lengths, dtype=torch.int32)
        self.rows, self.width = scores.shape
        self.ks = torch.arange(self.rows,dtype=torch.int32)*19+13
        self.ke = self.ks+self.lengths
        self.q = torch.zeros(self.rows,1,1)
        self.kv = (torch.empty(self.width+int(self.ks.max()),1),
                   torch.empty(self.width+int(self.ks.max())))
        self.w = torch.zeros(self.rows,1)
        self.fault = fault
        self.scored = []
        self.launched = []
        self.observed = torch.zeros_like(scores,dtype=torch.bool)

    def block_scores(self, s, e, span):
        out = torch.full((self.rows,span),float('nan'))
        for row in range(self.rows):
            n = int(e[row]-s[row])
            off = int(s[row]-self.ks[row])
            out[row,:n] = self.scores[row,off:off+n]
        return out

    def score(self,q,kv,w,s,e,span,**kw):
        self.scored.append(int(s[0]-self.ks[0]))
        return self.block_scores(s,e,span)

    def launch(self,q,kv,w,s,e,span,offset,bits,cut,cap,*,direct_bf16=False,audit=False):
        self.launched.append(offset)
        live = e-s
        scores = self.block_scores(s,e,span)
        keys,_ = pack_reference(scores,live,offset,bits)
        keep = keys > cut[:,None]
        counters = keep.sum(dim=1,dtype=torch.int32)
        tiles = (span+63)//64
        counts = torch.zeros(self.rows,tiles,3,dtype=torch.int32)
        out = torch.zeros(self.rows,cap,dtype=torch.int64)
        for row in range(self.rows):
            # Reversed order simulates arbitrary CTA atomic reservation order.
            actual = keys[row,keep[row]].flip(0)[:cap]
            out[row,:actual.numel()] = actual
            for t in range(tiles):
                n = min(64,max(0,int(live[row])-64*t))
                counts[row,t,0] = n
                counts[row,t,1] = keep[row,64*t:64*t+n].sum()
                counts[row,t,2] = torch.isnan(scores[row,64*t:64*t+n]).sum()
        if offset == 128:
            if self.fault == 'missing_tile':
                counts[0,0,0] -= 1
            elif self.fault == 'counter':
                counters[0] += 1
            elif self.fault == 'duplicate':
                out[0,1] = out[0,0]
            elif self.fault == 'wrong_score':
                out[0,0] += 1 << bits
            elif self.fault == 'bad_id':
                out[0,0] = (out[0,0] >> bits) << bits
            elif self.fault == 'missing_key':
                out[0,0] = 0
        return out,counters,counts,scores if audit else None

    def observe(self, scores, offset, live):
        for row,n in enumerate(live.tolist()):
            self.assert_live(row,offset,n,scores)

    def assert_live(self,row,offset,n,scores):
        assert not self.observed[row,offset:offset+n].any()
        assert torch.equal(scores[row,:n].view(torch.int32),
                           self.scores[row,offset:offset+n].view(torch.int32))
        self.observed[row,offset:offset+n] = True

    def run(self,k=7,block=128,*,audit=True):
        info = {}
        args = (self.score,self.q,self.kv,self.w,self.ks,self.ke,self.width,k,block)
        ids,bad = compact_stream_topk(*args,launch=self.launch,telemetry=info,
                                      observer=self.observe if audit else None)
        expected,flags = stream_topk(*args)
        assert torch.equal(ids,expected)
        if audit:
            mask = torch.arange(self.width)[None,:] < self.lengths[:,None]
            assert torch.equal(self.observed,mask)
        return ids,bad,flags,info


class CompactTests(unittest.TestCase):
    def fixture(self, ascending=False, fault=None):
        x = torch.arange(513,dtype=torch.float32)
        if not ascending:
            x = x.flip(0)
        return Fixture(x.repeat(3,1),[513,257,7],fault)

    def test_no_overflow(self):
        f = self.fixture()
        _,bad,flags,info = f.run()
        self.assertTrue(torch.equal(bad,flags))
        self.assertEqual(info['fused_blocks'],4)
        self.assertEqual(info['overflow_blocks'],0)
        self.assertEqual(info['dense_blocks'],1)
        self.assertTrue(info['audit_ok'])

    def test_overflow_recovers_exact_frontier(self):
        f = self.fixture(ascending=True)
        _,bad,flags,info = f.run()
        self.assertTrue(torch.equal(bad,flags))
        self.assertGreater(info['overflow_blocks'],0)
        self.assertEqual(info['dense_blocks'],1+info['overflow_blocks'])
        self.assertTrue(info['audit_ok'])

    def test_random_ragged(self):
        gen = torch.Generator().manual_seed(2027)
        for width in (129,257,513):
            x = torch.stack([torch.randperm(width,generator=gen).float() for _ in range(5)])
            f = Fixture(x,[0,7,128,width-1,width])
            _,bad,flags,info = f.run()
            self.assertTrue(torch.equal(bad,flags))
            self.assertTrue(info['audit_ok'])

    def test_tie_cross_segment(self):
        x = torch.arange(513,dtype=torch.float32).flip(0)
        x[256] = x[6]
        _,bad,flags,info = Fixture(x[None,:],[513]).run()
        self.assertTrue(bool(bad[0]) and bool(flags[0]))
        self.assertTrue(info['audit_ok'])

    def test_signed_zero_nan_and_infinity(self):
        x = torch.full((3,513),-float('inf'))
        x[0,:5] = float('inf')
        x[0,6:9] = torch.tensor([-0.,0.,-0.])
        x[1,256] = float('nan')
        x[2,:7] = torch.arange(7,dtype=torch.float32)
        _,bad,flags,info = Fixture(x,[513,513,7]).run()
        self.assertEqual(bad.tolist(),[True,True,False])
        self.assertTrue(torch.equal(bad,flags))
        self.assertTrue(info['audit_ok'])

    def test_empty_rows(self):
        _,bad,flags,info = Fixture(torch.zeros(2,513),[0,0]).run()
        self.assertFalse(bool(bad.any()))
        self.assertTrue(torch.equal(bad,flags))
        self.assertEqual(info['fused_blocks'],0)

    def test_guarded_without_audit(self):
        _,bad,flags,info = self.fixture().run(audit=False)
        self.assertTrue(torch.equal(bad,flags))
        self.assertEqual(info['dense_blocks'],1)

    def test_large_k_partial_final_block(self):
        x = torch.arange(8195,dtype=torch.float32).flip(0)
        _,bad,flags,info = Fixture(x.repeat(2,1),[8195,2048]).run(k=2048,block=4096)
        self.assertTrue(torch.equal(bad,flags))
        self.assertTrue(info['audit_ok'])

    def test_corrupt_metadata_detected(self):
        for fault in ('missing_tile','counter','duplicate','bad_id','missing_key'):
            with self.subTest(fault=fault):
                _,bad,flags,info = self.fixture(ascending=True,fault=fault).run()
                self.assertTrue(bool(bad[0]))
                self.assertFalse(info['audit_ok'])
                self.assertGreater(info['integrity_blocks'],0)

    def test_wrong_score_detected_by_shadow(self):
        _,bad,flags,info = self.fixture(ascending=True,fault='wrong_score').run()
        self.assertTrue(bool(bad[0]))
        self.assertFalse(info['audit_ok'])
        self.assertGreater(info['integrity_blocks'],0)

    def test_corrupt_without_audit_repaired(self):
        _,bad,flags,info = self.fixture(ascending=True,fault='missing_key').run(audit=False)
        self.assertTrue(bool(bad[0]))
        self.assertGreater(info['integrity_blocks'],0)

    def test_invalid_range_flag(self):
        f = self.fixture()
        f.ks[0] = -1
        f.ke[0] = -1
        f.ks[1] = -1
        f.ke[1] = -1
        f.ks[2] = -1
        f.ke[2] = -1
        ids,bad = compact_stream_topk(f.score,f.q,f.kv,f.w,f.ks,f.ke,f.width,7,128,launch=f.launch)
        self.assertTrue(bool(bad.all()))
        self.assertTrue(bool((ids==-1).all()))
        self.assertEqual(f.launched,[])


if __name__ == '__main__':
    unittest.main()
