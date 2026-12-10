"""CPU tests of the exact integer-key contract, not Triton execution."""
import importlib.util
import pathlib
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "merge_ref", ROOT / "overlay/vllm/v1/attention/ops/sm80_context_merge.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def order(bits):
    u = bits.to(torch.int64) & 0xFFFFFFFF
    u = torch.where((u & 0x7FFFFFFF) == 0, 0, u)
    return u ^ torch.where((u & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)


def is_nan(bits):
    return (bits.to(torch.int64) & 0x7FFFFFFF) > 0x7F800000


def decode_order(ordered):
    raw = ordered ^ torch.where((ordered & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
    raw = torch.where(ordered == 0, 0xFF800000, raw)
    return raw.to(torch.int32).view(torch.float32)


def keyed_merge(gathered, ends, world, k):
    rows, slots = ends.numel(), world*k
    p = gathered.reshape(world, rows, k, 2).transpose(0, 1).reshape(rows, slots, 2)
    ids, bits = p[..., 0], p[..., 1].contiguous()
    valid = (ids >= 0) & (ids < ends[:, None]) & ~is_nan(bits)
    b = (slots - 1).bit_length()
    mask = (1 << b) - 1
    keys = (torch.where(valid, order(bits), 0) << b) | (mask - torch.arange(slots))
    top = keys.topk(k, dim=1, sorted=False).values
    selected = ids.gather(1, mask - (top & mask))
    selected = torch.where((top >> b) != 0, selected, -1).sort(dim=1).values
    pivot = decode_order((top >> b).amin(dim=1))
    bad = ((selected < 0) | (selected >= ends[:, None])).any(dim=1)
    bad |= (selected[:, 1:] == selected[:, :-1]).any(dim=1)
    i = torch.arange(k, dtype=torch.int32)[None, :]
    short = ends <= k
    return torch.where(short[:, None], torch.where(i < ends[:, None], i, -1), selected), pivot, bad & ~short


def run(scores, ends, world, k):
    width = (scores.shape[1] + world - 1) // world
    full = torch.nn.functional.pad(scores, (0, width*world-scores.shape[1]), value=float('nan'))
    shards = [full[:, r*width:(r+1)*width].contiguous() for r in range(world)]
    packets = torch.cat([ref.local_packet(s, ends, r*width, k) for r,s in enumerate(shards)])
    selected, pivot, bad = keyed_merge(packets, ends, world, k)
    counts = torch.cat([ref.local_certificate(s, ends, r*width, pivot, selected, bad) for r,s in enumerate(shards)])
    return selected, bool(ref.needs_stock(counts, ends, world, k, bad))


class KeyContract(unittest.TestCase):
    def test_fp32_bit_order_roundtrip(self):
        special = torch.tensor([0, 0x80000000, 1, 0x80000001, 0x007FFFFF,
                                0x807FFFFF, 0x00800000, 0x80800000,
                                0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000,
                                0xFF800000, 0x7F800001, 0xFFC00000], dtype=torch.int64)
        gen = torch.Generator().manual_seed(2027)
        bits = torch.cat([special, torch.randint(0, 2**32, (100000,), generator=gen)]).to(torch.int32)
        values = bits.view(torch.float32)
        self.assertTrue(torch.equal(is_nan(bits), torch.isnan(values)))
        bits = bits[~is_nan(bits)]
        values = bits.view(torch.float32)
        ranked = order(bits)
        self.assertTrue(torch.equal(values[ranked.argsort()], values.sort().values))
        canonical = torch.where(values == 0, torch.zeros_like(values), values)
        self.assertTrue(torch.equal(decode_order(ranked).view(torch.int32), canonical.view(torch.int32)))

    def test_unique_keys_even_when_all_scores_tie(self):
        slots = 8*2048
        zero = torch.zeros(slots, dtype=torch.int32)
        keys = (order(zero) << 14) | (slots-1-torch.arange(slots))
        self.assertEqual(keys.unique().numel(), slots)
        self.assertTrue(bool((keys >= 0).all()))
        self.assertEqual((slots-1-(keys.topk(2048).values & (slots-1))).tolist(), list(range(2048)))

    def check_case(self, scores, ends, world, k):
        ids, fallback = run(scores, ends, world, k)
        reject = False
        for i,n in enumerate(ends.tolist()):
            live = scores[i,:n]
            if torch.isnan(live).any():
                reject = True
                continue
            if n <= k:
                self.assertEqual(sorted(ids[i].tolist()), [-1]*(k-n)+list(range(n)))
                continue
            cutoff = live.topk(k).values.min()
            expected = torch.where(live >= cutoff)[0].tolist()
            if len(expected) == k:
                self.assertEqual(sorted(ids[i].tolist()), expected)
            else:
                reject = True
        self.assertEqual(fallback, reject)

    def test_random_exact_sets(self):
        gen = torch.Generator().manual_seed(99)
        for k in (1,7,17):
            for n in (21,113,127):
                scores = torch.stack([torch.randperm(n,generator=gen).float() for _ in range(5)])
                self.check_case(scores, torch.tensor([0,1,17,n-1,n],dtype=torch.int32).clamp(max=n),8,k)

    def test_ties_signed_zeros_nan_inf(self):
        scores = torch.tensor([[3.,2.,2.,-1.,-2.,-3.], [1.,0.,-0.,-1.,-2.,-3.],
                               [float('inf'),3.,2.,1.,0.,float('-inf')],
                               [3.,2.,1.,float('nan'),0.,-1.]])
        for n in (2,4,6):
            for k in (2,3):
                self.check_case(scores, torch.full((4,),n,dtype=torch.int32),8,k)

    def test_real_context_size(self):
        n = 1048576
        scores = torch.arange(n,dtype=torch.float32).repeat(5,1)
        self.check_case(scores, torch.tensor([0,2048,131071,131089,n],dtype=torch.int32),8,2048)


if __name__ == '__main__':
    unittest.main()
