import unittest
import sys
import types
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "overlay/vllm/v1/attention/ops"))
import sm80_indexer_audit as audit
import torch
from sm80_indexer_audit import (same_bits, replica_equal, row_selection,
                                unique_sets_equal, covers_rows, ScoreObserver)


class FakeTP:
    def __init__(self, corrupt_first=False):
        self.calls = 0
        self.corrupt_first = corrupt_first
    def broadcast(self, tensor, src=0):
        self.calls += 1
        if self.corrupt_first and self.calls == 1:
            tensor[0] ^= 1
        return tensor


class AuditTests(unittest.TestCase):
    def test_bits_signed_zero_and_nan(self):
        a = torch.tensor([0., float('nan')])
        b = a.clone()
        self.assertTrue(same_bits(a, b))
        b[0] = -0.
        self.assertFalse(same_bits(a, b))

    def test_broadcast_all_chunks_even_after_failure(self):
        t = torch.zeros(2**20 + 13, dtype=torch.uint8)
        tp = FakeTP(True)
        self.assertFalse(replica_equal(t, tp))
        self.assertEqual(tp.calls, 2)
        self.assertTrue(replica_equal(t, FakeTP()))

    def test_selection_unique_and_ties(self):
        scores = torch.tensor([[5.,4.,3.,2.], [5.,4.,4.,2.]])
        a = torch.tensor([[0,1],[0,1]], dtype=torch.int32)
        b = torch.tensor([[1,0],[2,0]], dtype=torch.int32)
        self.assertEqual(row_selection(scores,[4,4],a), ([True,True],[False,True]))
        self.assertEqual(row_selection(scores,[4,4],b), ([True,True],[False,True]))
        self.assertTrue(unique_sets_equal(a,b,[False,True]))
        self.assertFalse(unique_sets_equal(a,b,[False,False]))

    def test_invalid_candidates(self):
        scores = torch.tensor([[5.,4.,3.,2.]])
        for ids in ([0,0],[0,4],[0,2],[0,-1],[0,-2]):
            self.assertFalse(row_selection(scores,[4],torch.tensor([ids]))[0][0])

    def test_short_nan_and_padding(self):
        scores = torch.tensor([[float('-inf'),3.,float('nan')], [1.,2.,3.]])
        ids = torch.tensor([[1,0],[-1,-1]])
        self.assertEqual(row_selection(scores,[2,0],ids),([True,True],[False,False]))
        self.assertFalse(row_selection(scores,[3,0],ids)[0][0])

    def test_coverage_gap_overlap_and_empty(self):
        self.assertTrue(covers_rows([(0,0,2),(0,2,3),(1,0,0)], [5,0]))
        self.assertFalse(covers_rows([(0,0,2),(0,3,2)], [5]))
        self.assertFalse(covers_rows([(0,0,3),(0,2,3)], [5]))
        self.assertFalse(covers_rows([(1,0,1)], [1]))
        self.assertFalse(covers_rows([(0,0,6)], [5]))

    def test_observer_detects_one_bit_and_wrong_interval(self):
        stock = torch.arange(20,dtype=torch.float32).reshape(2,10)
        obs = ScoreObserver(stock,[8,10])
        obs.record(stock[:,2:6],2,torch.tensor([4,4]))
        self.assertTrue(obs.ok)
        self.assertEqual(obs.segments, [(0,2,4),(1,2,4)])
        wrong = stock[1:2,6:8].clone()
        wrong.view(torch.int32)[0,0] ^= 1
        obs.record(wrong,6,torch.tensor([2]),first_row=1)
        self.assertFalse(obs.ok)
        obs = ScoreObserver(stock,[8,10])
        obs.record(stock[:1,:2],9,torch.tensor([2]))
        self.assertFalse(obs.ok)

    def test_observer_ignores_unwritten_tail(self):
        stock = torch.tensor([[1.,2.,3.,4.]])
        obs = ScoreObserver(stock,[2])
        obs.record(torch.tensor([[1.,2.,float('nan'),float('nan')]]),0,torch.tensor([2]))
        obs.record(torch.empty(1,4),8,torch.tensor([0]))
        self.assertTrue(obs.ok)
        self.assertTrue(covers_rows(obs.segments,[2]))


class ShadowTests(unittest.TestCase):
    def run_shadow(self, corrupt=False, skip_fallback=False):
        scores = torch.tensor([[5.,4.,4.,2.]])
        stock_ids = torch.tensor([[0,1]], dtype=torch.int32)
        candidate_ids = torch.tensor([[0,2]], dtype=torch.int32)
        output = torch.full_like(stock_ids, -1)
        reports = []
        tp = FakeTP()
        tp.world_size = 1
        tp.rank_in_group = 0

        def selector(logits, lens, next_n, out, k, max_len):
            out.copy_(stock_ids)

        def candidate(mode, q, cache, weights, lens, table, max_len,
                      indices, out, backend, max_seq_len, tp, *, guard_status,
                      _observer):
            local = scores.clone()
            if corrupt:
                local[0,0] = 0.
            _observer.record(local, 0, lens)
            out.copy_(candidate_ids)
            guard_status.fill_(not skip_fallback)
            return True

        mods = {
            'vllm.model_executor.layers.indexer_topk': types.SimpleNamespace(get_indexer_topk=lambda _: selector),
            'vllm.v1.attention.ops.mqa_logits_triton': types.SimpleNamespace(fp8_paged_mqa_logits_triton=lambda *args: scores),
            'vllm.v1.attention.ops.sm80_tp_indexer': types.SimpleNamespace(row_ends=lambda lens, b, n: lens.reshape(-1), sharded_topk=candidate),
        }
        with patch.dict(sys.modules, mods), patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False), patch.object(audit, '_gather_objects', side_effect=lambda obj, tp: [obj]), patch.object(audit, '_emit', side_effect=lambda tp, obj: reports.append(obj)):
            args = ('context-merge', torch.zeros(1,1,32,128,dtype=torch.float8_e4m3fn),
                    torch.zeros(1,4,1,132,dtype=torch.uint8), torch.zeros(1,32),
                    torch.tensor([4],dtype=torch.int32), torch.tensor([[0]],dtype=torch.int32),
                    4, None, output, 'auto', 4, tp)
            if corrupt or skip_fallback:
                with self.assertRaisesRegex(RuntimeError, 'candidate mismatch'):
                    audit.shadow_topk(*args)
                self.assertEqual(reports[-1]['status'], 'FAIL_CANDIDATE')
                self.assertTrue(bool((output == -1).all()))
            else:
                self.assertTrue(audit.shadow_topk(*args))
                self.assertTrue(torch.equal(output, stock_ids))
                self.assertEqual(reports[-1]['status'], 'PASS')
                self.assertTrue(reports[-1]['stock_returned'])
                self.assertTrue(reports[-1]['fallback'])

    def test_shadow_returns_stock_on_different_valid_tied_set(self):
        self.run_shadow()

    def test_shadow_rejects_score_corruption(self):
        self.run_shadow(corrupt=True)

    def test_shadow_rejects_unprotected_tie(self):
        self.run_shadow(skip_fallback=True)


if __name__ == '__main__':
    unittest.main()
