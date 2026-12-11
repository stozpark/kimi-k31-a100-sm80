"""CPU control-flow tests; GPU scorer, certificate and collectives are mocked."""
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
        i = ids[row]
        i = i[i >= 0].long()
        expected = s.topk(min(K, n)).values
        ok = (i.numel() == min(K, n) and i.unique().numel() == i.numel()
              and bool((i < n).all()) and not bool(torch.isnan(s).any()))
        valid.append(ok and torch.equal(s[i].sort(descending=True).values, expected))
        ties.append(n > K and int((s >= expected[-1]).sum()) > K)
    return valid, ties


class Contract(unittest.TestCase):
    def test_partition_and_padding(self):
        for rows in (1, 31, 32, 33, 35, 37, 64, 127, 4096, 12288):
            parts = [m.row_partition(rows, r, WORLD) for r in range(WORLD)]
            ids = [x for first, last, _ in parts for x in range(first, last)]
            self.assertEqual(ids, list(range(rows)))
            self.assertTrue(all(last-first <= per for first,last,per in parts))
            self.assertEqual(len({p[2] for p in parts}), 1)

    def run_case(self, *, rows=32, rank=0, mode='guarded', tie=False,
                 remote_bad=False, replica_ok=True, unsupported=False):
        scores = torch.arange(W, dtype=torch.float32).repeat(rows, 1)
        if tie:
            scores[0].zero_()
        q = torch.zeros((rows, 32, 128)).to(torch.float8_e4m3fn)
        weights = torch.zeros(rows, 32)
        weights[:, 0] = torch.arange(rows)
        kv = (torch.zeros(W, 128).to(torch.float8_e4m3fn), torch.ones(W))
        ks = torch.zeros(rows, dtype=torch.int32)
        ke = torch.full_like(ks, W)
        output = torch.full((rows, K), -1, dtype=torch.int32)
        calls, reports = [], []
        candidate = scores.topk(K, dim=1).indices.to(torch.int32)
        stock = candidate.clone()
        if tie:
            candidate[0] = torch.arange(K, dtype=torch.int32)
            stock[0] = torch.arange(W-K, W, dtype=torch.int32)
        first, last, per = m.row_partition(rows, rank, WORLD)
        packets = torch.full((WORLD*per, K+4), -1, dtype=torch.int32)
        packets[:rows, :K] = candidate
        packets[:rows, K] = 0
        if tie:
            packets[0, K] = 1
        if remote_bad:
            packets[rows-1, K] = 1

        class TP:
            world_size = WORLD
            rank_in_group = rank
            def all_gather(self, packet, dim=0):
                if not remote_bad or rank != WORLD-1:
                    self_outer.assertTrue(torch.equal(packet, packets[rank*per:(rank+1)*per]))
                return packets

        class Selector:
            def forward_prefill(self, logits, starts, ends, out, k):
                out.copy_(stock if len(logits) == rows else candidate[first:last])

        def score(q, kv, weights, ks, ke, width):
            calls.append(len(q))
            return scores[weights[:,0].long()].clone()

        def cert(s, lengths, ids):
            valid, ties = oracle(s, lengths.tolist(), ids)
            return torch.tensor([not ok or t for ok,t in zip(valid,ties)])

        def sets_equal(a, b, ties):
            return all(t or torch.equal(a[i].sort().values, b[i].sort().values)
                       for i,t in enumerate(ties))

        self_outer = self
        modules = {
            'vllm.model_executor.layers.indexer_topk': types.SimpleNamespace(get_indexer_topk=lambda _: Selector()),
            'vllm.v1.attention.ops.mqa_logits_triton': types.SimpleNamespace(fp8_mqa_logits_triton=score),
            'vllm.v1.attention.ops.sm80_indexer_audit': types.SimpleNamespace(
                _gather_objects=lambda obj,tp: [obj]*WORLD,
                _emit=lambda tp,obj: reports.append(obj),
                replica_equal=lambda a,tp: replica_ok,
                row_selection=oracle, same_bits=lambda a,b: torch.equal(a.view(torch.int32),b.view(torch.int32)),
                unique_sets_equal=sets_equal),
        }
        with patch.dict(sys.modules, modules), patch.object(m, 'certify', side_effect=cert), patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False):
            args = (mode,q,kv,weights,ks,ke,W,output,'bad' if unsupported else 'auto',TP())
            if not replica_ok:
                with self.assertRaisesRegex(RuntimeError, 'exact score/selection mismatch'):
                    m.run_window(*args)
                self.assertTrue(bool((output == -1).all()))
                self.assertEqual(reports[-1]['status'], 'FAIL_PREFILL')
                return
            handled = m.run_window(*args)
        if unsupported:
            self.assertFalse(handled)
            self.assertEqual(calls, [])
            self.assertTrue(bool((output == -1).all()))
            return
        self.assertTrue(handled)
        use_stock = mode == 'shadow' or tie or remote_bad
        self.assertTrue(torch.equal(output, stock if use_stock else candidate))
        expected_calls = ([last-first] if last > first else []) + ([rows] if use_stock else [])
        self.assertEqual(calls, expected_calls)
        if mode == 'shadow':
            self.assertTrue(reports[-1]['stock_returned'])
            self.assertEqual(reports[-1]['status'], 'PASS')

    def test_unique_fast_path(self):
        self.run_case()

    def test_tie_falls_back(self):
        self.run_case(tie=True)

    def test_remote_flag_falls_back(self):
        self.run_case(remote_bad=True)

    def test_empty_owner_still_gathers(self):
        self.run_case(rows=33,rank=7)

    def test_shadow_returns_stock_even_when_tied_sets_differ(self):
        self.run_case(mode='shadow',tie=True)

    def test_shadow_fails_on_replica_mismatch(self):
        self.run_case(mode='shadow',replica_ok=False)

    def test_unsupported_returns_without_scoring(self):
        self.run_case(unsupported=True)


if __name__ == '__main__':
    unittest.main()
