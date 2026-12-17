"""CPU execution of selective dispatch; CUDA scorer/selector/certificate are mocked."""
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'prefill_shard', ROOT / 'overlay/vllm/v1/attention/ops/sm80_prefill_shard.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
K, W, WORLD = 2048, 4096, 8


def oracle(scores, lengths, ids):
    valid, ties = [], []
    for row, n in enumerate(lengths):
        s = scores[row, :n]
        i = ids[row][ids[row] >= 0].long()
        expected = s.topk(min(K,n)).values
        valid.append(i.numel() == min(K,n) and i.unique().numel() == i.numel()
                     and bool((i < n).all()) and torch.equal(s[i].sort(descending=True).values, expected))
        ties.append(n > K and int((s >= expected[-1]).sum()) > K)
    return valid, ties


class Selective(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(m.fallback_runs([0,1,1,0,1,0]),[(1,3),(4,5)])
        self.assertEqual(m.fallback_runs([0]*16),[])
        self.assertEqual(m.fallback_runs([1]*16),[(0,16)])
        self.assertEqual(m.fallback_runs([1,0]*9),[(0,18)])
        for bits in range(256):
            flags = [(bits >> i) & 1 for i in range(8)]
            self.assertEqual([i for lo,hi in m.fallback_runs(flags) for i in range(lo,hi)],
                             [i for i,f in enumerate(flags) if f])

    def case(self, mode='guarded-rows', rows=32, rank=0, rejected=(), ties=(),
             direct=False, repair_set_error=False, repair_bit_error=False,
             owner_bit_error=False, unsupported=False, full=False,
             invalid_repair=False, wrong_unique_repair=False, aa_set_variation=False,
             aa_order_variation=False):
        scores = torch.arange(W,dtype=torch.float32).repeat(rows,1)
        for row in ties:
            scores[row].zero_()
        candidate = scores.topk(K,dim=1).indices.to(torch.int32)
        stock = candidate.clone()
        for row in ties:
            candidate[row] = torch.arange(K,dtype=torch.int32)
            stock[row] = torch.arange(W-K,W,dtype=torch.int32)
        q = torch.zeros(rows,32,128).to(torch.float8_e4m3fn)
        kv = (torch.zeros(W,128).to(torch.float8_e4m3fn),torch.ones(W))
        weights = torch.zeros(rows,32)
        weights[:,0] = torch.arange(rows)
        ks = torch.zeros(rows,dtype=torch.int32)
        ke = torch.full_like(ks,W)
        out = torch.full((rows,K),-1,dtype=torch.int32)
        first,last,per = m.row_partition(rows,rank,WORLD)
        packets = torch.full((WORLD*per,K+4),-1,dtype=torch.int32)
        packets[:rows,:K] = candidate
        packets[:rows,K] = 0
        packets[list(rejected),K] = 1
        calls,reports = [],[]
        self_outer = self

        class TP:
            world_size = WORLD
            rank_in_group = rank
            def all_gather(self, packet, dim=0):
                self_outer.assertTrue(torch.equal(packet,packets[rank*per:(rank+1)*per]))
                return packets

        class Selector:
            reference_calls = 0
            def forward_prefill(self, logits, starts, ends, out, k):
                indices,_,kind = calls[-1]
                repeat = kind == 'reference' and self.reference_calls > 0
                if kind == 'reference':
                    self.reference_calls += 1
                base = candidate if (kind == 'owner' or
                                     (kind == 'repair' and repair_set_error) or
                                     (repeat and aa_set_variation)) else stock
                out.copy_(base[list(indices)])
                if repeat and aa_order_variation:
                    out.copy_(out.flip(1))
                if kind == 'repair' and invalid_repair:
                    out[0,0] = out[0,1]
                if kind == 'repair' and wrong_unique_repair:
                    out[0,0] = 0

        def scorer(q,kv,weights,ks,ke,width,*,direct_bf16=False):
            indices = tuple(weights[:,0].long().tolist())
            if not calls and first < last:
                kind = 'owner'
            elif mode.startswith('shadow') and not any(c[2] == 'reference' for c in calls):
                kind = 'reference'
            else:
                kind = 'repair'
            calls.append((indices,direct_bf16,kind))
            s = scores[list(indices)].clone()
            if (kind == 'owner' and owner_bit_error) or (kind == 'repair' and repair_bit_error):
                s.view(torch.int32)[0,1] ^= 1
            return s

        def cert(s,ends,ids):
            return torch.tensor([i in rejected for i in range(first,last)])

        modules = {
            'vllm.model_executor.layers.indexer_topk': types.SimpleNamespace(get_indexer_topk=lambda _: Selector()),
            'vllm.v1.attention.ops.mqa_logits_triton': types.SimpleNamespace(fp8_mqa_logits_triton=scorer),
            'vllm.v1.attention.ops.sm80_indexer_audit': types.SimpleNamespace(
                _gather_objects=lambda obj,tp: [obj]*WORLD,
                _emit=lambda tp,obj: reports.append(obj),
                replica_equal=lambda a,tp: True,
                row_selection=oracle,
                same_bits=lambda a,b: torch.equal(a.view(torch.int32),b.view(torch.int32)),
                unique_sets_equal=lambda a,b,t: all(tie or torch.equal(a[i].sort().values,b[i].sort().values) for i,tie in enumerate(t))),
        }
        with patch.dict(sys.modules,modules), patch.object(m,'certify',side_effect=cert), patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            args = (mode,q,kv,weights,ks,ke,W,out,'bad' if unsupported else 'auto',TP())
            if invalid_repair or wrong_unique_repair or repair_bit_error or owner_bit_error:
                with self.assertRaisesRegex(RuntimeError,'exact score/selection mismatch'):
                    m.run_window(*args,direct_bf16=direct,full_repair=full)
                self.assertTrue(bool((out == -1).all()))
                self.assertEqual(reports[-1]['status'],'FAIL_PREFILL')
                return
            handled = m.run_window(*args,direct_bf16=direct,full_repair=full)
        if unsupported:
            self.assertFalse(handled)
            self.assertEqual(calls,[])
            return
        self.assertTrue(handled)
        flags = [i in rejected for i in range(rows)]
        runs = m.fallback_runs(flags) if mode.endswith('-rows') and not full else ([(0,rows)] if rejected else [])
        expected = candidate.clone()
        for lo,hi in runs:
            expected[lo:hi] = stock[lo:hi]
        if mode.startswith('shadow'):
            expected = stock
            self.assertEqual(reports[-1]['status'],'PASS')
            report = reports[-1]
            self.assertTrue(report['repair_semantic_selection'])
            self.assertEqual(report['model_quality_gate'], 'NOT_EVALUATED')
            census = report['selection_deltas_per_rank'][rank]
            if repair_set_error:
                self.assertFalse(report['repair_exact_set'])
                self.assertEqual(census['candidate_ab']['tied_set_changed'], len(ties))
            if aa_set_variation:
                self.assertEqual(census['stock_aa']['tied_set_changed'], len(ties))
            if aa_order_variation:
                self.assertEqual(census['stock_aa']['order_only'], rows)
        self.assertTrue(torch.equal(out,expected))
        expected_calls = [(tuple(range(first,last)),direct,'owner')] if first < last else []
        if mode.startswith('shadow'):
            expected_calls.append((tuple(range(rows)),False,'reference'))
        if not mode.startswith('shadow') or mode.endswith('-rows'):
            expected_calls += [(tuple(range(lo,hi)),False,'repair') for lo,hi in runs]
        self.assertEqual(calls,expected_calls)

    def test_image_repair_geometry(self):
        for mode in ('shadow-rows', 'guarded-rows'):
            self.case(mode, rejected=(7,), ties=(7,), full=True)
            self.case(mode, full=True)
        self.case('shadow-rows', rejected=(7,), ties=(7,), full=True, repair_set_error=True)

    def test_fast_path_small_window(self):
        self.case(rows=8,direct=True)

    def test_selective_local_and_remote(self):
        self.case(rejected=(1,2,30),ties=(1,2,30),direct=True)

    def test_fragmented_full_fallback(self):
        self.case(rejected=tuple(range(0,18,2)))

    def test_empty_owner_collective(self):
        self.case(rows=9,rank=7,rejected=(1,))

    def test_legacy_full_window(self):
        self.case(mode='guarded',rejected=(1,),ties=(1,))

    def test_shadow_strict_pass(self):
        self.case(mode='shadow-rows',rejected=(1,30),ties=(1,30),direct=True)

    def test_shadow_records_alternative_valid_tied_set(self):
        self.case(mode='shadow-rows',rejected=(1,),ties=(1,),repair_set_error=True)

    def test_shadow_records_native_aa_tie_and_order_variation(self):
        self.case(mode='shadow-rows',rejected=(1,),ties=(1,),full=True,
                  aa_set_variation=True,repair_set_error=True)
        self.case(mode='shadow-rows',aa_order_variation=True)

    def test_shadow_rejects_invalid_repair_at_tie(self):
        self.case(mode='shadow-rows',rejected=(1,),ties=(1,),invalid_repair=True)

    def test_shadow_rejects_wrong_unique_repair(self):
        self.case(mode='shadow-rows',rejected=(1,),wrong_unique_repair=True)

    def test_shadow_rejects_repair_bit_difference(self):
        self.case(mode='shadow-rows',rejected=(1,),repair_bit_error=True)

    def test_shadow_rejects_owner_bit_difference(self):
        self.case(mode='shadow-rows',direct=True,owner_bit_error=True)

    def test_unsupported(self):
        self.case(unsupported=True)

    def test_codec_reference_all_256(self):
        # Arithmetic reference only, not execution of the Triton codec.
        raw = torch.arange(256,dtype=torch.uint8)
        fp8 = raw.view(torch.float8_e4m3fn)
        expected = fp8.float().to(torch.bfloat16)
        c = raw.int()
        mag = c & 127
        normal = (mag << 4) + 0x3C00
        sub = torch.where(mag >= 4, 0x3B80 + (mag << 5),
              torch.where(mag >= 2,0x3B00 + (mag << 6),torch.where(mag == 1,0x3B00,0)))
        bits = torch.where(mag < 8,sub,normal)
        bits = torch.where(mag == 127,0x7FC0,bits) | ((c & 128) << 8)
        actual = bits.to(torch.int16).view(torch.bfloat16)
        finite = mag != 127
        self.assertTrue(torch.equal(actual.view(torch.int16)[finite],expected.view(torch.int16)[finite]))
        self.assertTrue(bool(torch.isnan(actual[~finite]).all()))


if __name__ == '__main__':
    unittest.main()
