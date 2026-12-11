"""CPU execution of streaming selection with an injected reference scorer."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

p = Path(__file__).resolve().parents[1] / 'overlay/vllm/v1/attention/ops/sm80_prefill_stream.py'
spec = importlib.util.spec_from_file_location('stream', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Stream(unittest.TestCase):
    def case(self, scores, starts, lengths, k=7, block=64):
        rows, width = scores.shape
        ks = torch.tensor(starts, dtype=torch.int32)
        ke = ks + torch.tensor(lengths, dtype=torch.int32)
        q = torch.zeros(rows, 1, 1)
        kv = (torch.zeros(max(starts)+width, 1), torch.ones(max(starts)+width))
        weights = torch.zeros(rows, 1)
        seen = torch.zeros_like(scores, dtype=torch.bool)

        def scorer(q, kv, weights, s, e, span):
            out = torch.full((rows, span), float('nan'))
            for i in range(rows):
                n, off = int(e[i]-s[i]), int(s[i]-ks[i])
                out[i, :n] = scores[i, off:off+n]
            return out

        def observer(out, offset, live):
            for i, n in enumerate(live.tolist()):
                self.assertFalse(bool(seen[i, offset:offset+n].any()))
                seen[i, offset:offset+n] = True
                self.assertTrue(torch.equal(out[i, :n].view(torch.int32),
                                            scores[i, offset:offset+n].view(torch.int32)))

        ids, bad = m.stream_topk(scorer, q, kv, weights, ks, ke, width, k, block,
                                 observer=observer)
        for i, n in enumerate(lengths):
            self.assertTrue(bool(seen[i, :n].all()))
            self.assertFalse(bool(seen[i, n:].any()))
            live = scores[i, :n]
            has_nan = bool(torch.isnan(live).any())
            clean = live[~torch.isnan(live)]
            expected = clean.topk(min(k, clean.numel())).values
            tie = n > k and clean.numel() > k and bool((clean >= expected[-1]).sum() > k)
            self.assertEqual(bool(bad[i]), has_nan or tie)
            if not has_nan:
                got = ids[i, ids[i] >= 0].long()
                self.assertEqual(got.numel(), min(k, n))
                self.assertEqual(got.unique().numel(), got.numel())
                self.assertTrue(bool((got < n).all()))
                self.assertTrue(torch.equal(live[got].sort(descending=True).values, expected))
        return ids, bad

    def test_ragged_random_unique(self):
        gen = torch.Generator().manual_seed(2027)
        for width in (65, 129, 257):
            scores = torch.stack([torch.randperm(width, generator=gen).float() for _ in range(5)])
            for block in (64, 128):
                self.case(scores, [0, 17, 0, 25, 9], [0, 3, 64, width-1, width], block=block)

    def test_cross_block_boundary_tie(self):
        x = torch.arange(130, dtype=torch.float32)
        x[0] = 123
        _, bad = self.case(x[None, :], [0], [130])
        self.assertTrue(bool(bad[0]))

    def test_local_tie_below_global_cutoff(self):
        x = torch.arange(130, dtype=torch.float32)
        x[:64] = -5
        _, bad = self.case(x[None, :], [0], [130])
        self.assertFalse(bool(bad[0]))

    def test_signed_zero_inf_and_subnormal(self):
        x = torch.full((3, 130), float('-inf'))
        x[0, :8] = torch.tensor([float('inf'), 3., 2., 1., 1e-45, -0., 0., -0.])
        x[1, :7] = torch.tensor([float('inf'), 3., 2., 1., 1e-45, -0., -1e-45])
        x[2, :3] = float('inf')
        _, bad = self.case(x, [0, 9, 17], [130, 7, 130])
        self.assertEqual(bad.tolist(), [True, False, True])

    def test_nan_live_not_padding(self):
        x = torch.arange(129, dtype=torch.float32).repeat(2, 1)
        x[:, 80] = float('nan')
        _, bad = self.case(x, [0, 17], [129, 64])
        self.assertEqual(bad.tolist(), [True, False])

    def test_large_k_and_partial_final_block(self):
        x = torch.arange(4099, dtype=torch.float32).repeat(2, 1)
        self.case(x, [0, 19], [4099, 2048], k=2048, block=4096)

    def test_certificate_rejects_duplicate_or_missing_key(self):
        x = torch.tensor([[10, 9, 8, 7]], dtype=torch.int64)
        with patch.object(torch.Tensor, 'topk', return_value=(torch.tensor([[10, 10]]), torch.tensor([[0, 0]]))):
            self.assertTrue(bool(m.checked_top(x, 2)[1]))
        with patch.object(torch.Tensor, 'topk', return_value=(torch.tensor([[9, 8]]), torch.tensor([[1, 2]]))):
            self.assertTrue(bool(m.checked_top(x, 2)[1]))
        self.assertFalse(bool(m.checked_top(x, 2)[1]))

    def test_pack_uses_numeric_order_and_padding(self):
        s = torch.tensor([[-float('inf'), -1., -1e-45, -0., 0., 1e-45, 1., float('inf'), float('nan')]])
        a, nan = m.pack_reference(s, torch.tensor([8]), 64, 8)
        self.assertEqual(int(a[0, -1]), 0)
        self.assertFalse(bool(nan[0]))
        order = a[0, :8] >> 8
        self.assertTrue(bool((order[1:] >= order[:-1]).all()))
        self.assertEqual(int(order[3]), int(order[4]))
        self.assertEqual((a[0, :8] & 255).tolist(), list(range(64, 72)))


if __name__ == '__main__':
    unittest.main()
