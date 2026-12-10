"""CPU contract tests of the exact context merge, without importing vLLM."""
import importlib.util
import itertools
import pathlib
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sm80_context_merge",
    ROOT / "overlay/vllm/v1/attention/ops/sm80_context_merge.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
local_packet, merge_packets = m.local_packet, m.merge_packets
local_certificate, needs_stock, pack_indices = m.local_certificate, m.needs_stock, m.pack_indices


def run(scores, ends, world, k):
    width = (scores.shape[1]+world-1)//world
    full = torch.nn.functional.pad(scores, (0, width*world-scores.shape[1]), value=float('nan'))
    local = [full[:, r*width:(r+1)*width] for r in range(world)]
    packets = torch.cat([local_packet(s, ends, r*width, k) for r,s in enumerate(local)])
    ids, pivot, bad = merge_packets(packets, ends, world, k)
    counts = torch.cat([local_certificate(s, ends, r*width, pivot, ids, bad) for r,s in enumerate(local)])
    return ids, bool(needs_stock(counts, ends, world, k, bad))


class Contract(unittest.TestCase):
    def check_case(self, scores, ends, world, k):
        ids, fallback = run(scores, ends, world, k)
        expected_fallback = False
        for i, n in enumerate(ends.tolist()):
            live = scores[i, :n]
            if torch.isnan(live).any():
                expected_fallback = True
            if n <= k:
                self.assertEqual(sorted(ids[i].tolist()), [-1]*(k-n)+list(range(n)))
                continue
            if torch.isnan(live).any():
                continue
            cutoff = live.topk(k).values.min()
            expected = torch.where(live >= cutoff)[0].tolist()
            if len(expected) != k:
                expected_fallback = True
            else:
                self.assertEqual(sorted(ids[i].tolist()), expected)
        self.assertEqual(fallback, expected_fallback)

    def test_exhaustive_small_scores(self):
        for k in (1,2,3):
            for world in (2,3,5):
                for values in itertools.product((-1.,0.,1.), repeat=4):
                    scores = torch.tensor([values]*5)
                    self.check_case(scores, torch.arange(5,dtype=torch.int32), world,k)

    def test_random_unique_non_aligned(self):
        gen = torch.Generator().manual_seed(2027)
        for world in (2,8):
            for k in (1,7,17):
                scores = torch.stack([torch.randperm(101,generator=gen).float() for _ in range(5)])
                self.check_case(scores, torch.tensor([0,1,17,99,101],dtype=torch.int32), world,k)

    def test_real_shape(self):
        n, k = 1048576, 2048
        scores = torch.arange(n, dtype=torch.float32).repeat(5, 1)
        ends = torch.tensor([0, 2048, 32768, n-1, n], dtype=torch.int32)
        self.check_case(scores, ends, 8, k)

    def test_nan_inf_padding(self):
        scores = torch.tensor([[float('inf'),4.,3.,float('-inf'),float('nan')],
                               [1.,1.,0.,float('nan'),float('-inf')]])
        for ends in ([4,3],[5,3],[4,4],[2,0]):
            self.check_case(scores, torch.tensor(ends,dtype=torch.int32), 3,2)

    def test_corrupt_candidate_and_duplicate(self):
        scores = torch.tensor([[4.,3.,2.,1.]])
        ends = torch.tensor([4],dtype=torch.int32)
        packets = torch.cat([local_packet(scores[:,:2],ends,0,2),local_packet(scores[:,2:],ends,2,2)])
        packets[0,0,0] = packets[0,1,0]
        ids,pivot,bad = merge_packets(packets,ends,2,2)
        counts = torch.cat([local_certificate(scores[:,:2],ends,0,pivot,ids),local_certificate(scores[:,2:],ends,2,pivot,ids)])
        self.assertTrue(bool(needs_stock(counts,ends,2,2,bad)))

    def test_missing_higher_score(self):
        scores = torch.tensor([[9.,8.,7.,6.]])
        ends = torch.tensor([4],dtype=torch.int32)
        packets = torch.cat([local_packet(scores[:,:2],ends,0,2),local_packet(scores[:,2:],ends,2,2)])
        packets[0,:,0] = -1
        ids,pivot,bad = merge_packets(packets,ends,2,2)
        counts = torch.cat([local_certificate(scores[:,:2],ends,0,pivot,ids),local_certificate(scores[:,2:],ends,2,pivot,ids)])
        self.assertTrue(bool(needs_stock(counts,ends,2,2,bad)))

    def test_score_id_misassociation(self):
        scores = torch.tensor([[9.,8.,7.,6.]])
        ends = torch.tensor([4],dtype=torch.int32)
        packets = torch.cat([local_packet(scores[:,:2],ends,0,2),local_packet(scores[:,2:],ends,2,2)])
        packets[0,:,0] = torch.tensor([2,3],dtype=torch.int32)
        ids,pivot,bad = merge_packets(packets,ends,2,2)
        counts = torch.cat([local_certificate(scores[:,:2],ends,0,pivot,ids),local_certificate(scores[:,2:],ends,2,pivot,ids)])
        self.assertTrue(bool(needs_stock(counts,ends,2,2,bad)))

    def test_native_packet_short_shard_and_invalid_ids(self):
        scores = torch.tensor([[float('-inf'), 7., float('nan'), 3.], [9., 8., 7., 6.]])
        ends = torch.tensor([12, 14], dtype=torch.int32)
        ids = torch.tensor([[-1, -1], [999, -1]], dtype=torch.int32)
        packet = pack_indices(scores, ends, 10, ids)
        self.assertEqual(packet[0, :, 0].tolist(), [10, 11])
        self.assertTrue(torch.equal(packet[0, :, 1].view(torch.float32), scores[0, :2]))
        self.assertEqual(packet[1, :, 0].tolist(), [-1, -1])

    def test_pivot_length_and_error_consensus(self):
        scores = torch.tensor([[9.,8.,7.,6.]])
        ends = torch.tensor([4],dtype=torch.int32)
        packets = torch.cat([local_packet(scores[:,:2],ends,0,2),local_packet(scores[:,2:],ends,2,2)])
        ids,pivot,bad = merge_packets(packets,ends,2,2)
        counts = torch.cat([local_certificate(scores[:,:2],ends,0,pivot,ids,bad),local_certificate(scores[:,2:],ends,2,pivot,ids,bad)])
        self.assertFalse(bool(needs_stock(counts,ends,2,2,bad)))
        for col in (3,4,5):
            corrupt = counts.clone()
            corrupt[1,col] ^= 1
            self.assertTrue(bool(needs_stock(corrupt,ends,2,2,bad)))

    def test_short_nan_fails_closed(self):
        scores = torch.tensor([[float('nan'), 1.]])
        self.assertTrue(run(scores, torch.tensor([1],dtype=torch.int32), 2, 2)[1])

if __name__ == '__main__':
    unittest.main()
