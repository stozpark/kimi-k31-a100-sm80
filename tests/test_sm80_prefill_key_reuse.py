"""CPU reference contracts for paired prefill; not a Triton execution test."""
import random
import unittest

import torch

TILE = 64


def plan_pair(starts, ends, width, num_keys, splits):
    """Enumerate defined stores, valid key reads, and logical load counts."""
    lengths = [min(max(e-s, 0), width) for s, e in zip(starts, ends)]
    stores = {}
    reads = 0
    for lo in range(0, len(starts), 2):
        group = list(range(lo, min(lo+2, len(starts))))
        same = len(group) == 2 and starts[group[0]] == starts[group[1]]
        tiles = [(lengths[i]+TILE-1)//TILE for i in group]
        for split in range(splits):
            for tile in range(split, max(tiles), splits):
                active = [i for i, t in zip(group, tiles) if tile < t]
                for lane in range(TILE):
                    pos = tile*TILE+lane
                    live_keys = [starts[i]+pos for i in active
                                 if pos < lengths[i] and 0 <= starts[i]+pos < num_keys]
                    reads += len(set(live_keys)) if same else len(live_keys)
                    for i in active:
                        if pos < width:
                            index = (i, pos)
                            if index in stores:
                                raise AssertionError('duplicate store')
                            key = starts[i]+pos
                            stores[index] = key if pos < lengths[i] and 0 <= key < num_keys else -1
    return stores, reads


def stock_plan(starts, ends, width, num_keys):
    stores = {}
    reads = 0
    for row, (s, e) in enumerate(zip(starts, ends)):
        n = min(max(e-s, 0), width)
        for pos in range(min(width, ((n+TILE-1)//TILE)*TILE)):
            key = s+pos
            valid = pos < n and 0 <= key < num_keys
            stores[row, pos] = key if valid else -1
            reads += int(valid)
    return stores, reads


class PairContract(unittest.TestCase):
    def test_random_ragged_and_invalid_ranges(self):
        rng = random.Random(2027)
        for _ in range(150):
            rows = rng.randrange(1, 12)
            width = rng.randrange(1, 260)
            num_keys = rng.randrange(0, 300)
            starts = [rng.randrange(-10, 100) for _ in range(rows)]
            if rng.randrange(2):
                starts[1::2] = starts[::2][:rows//2]
            ends = [s+rng.randrange(-4, width+10) for s in starts]
            expected, base = stock_plan(starts, ends, width, num_keys)
            for splits in (1, 2, 5, 17):
                got, reads = plan_pair(starts, ends, width, num_keys, splits)
                self.assertEqual(got, expected)
                self.assertLessEqual(reads, base)

    def test_same_start_and_causal_boundary(self):
        a, reads = plan_pair([17,17], [17+65,17+130], 133, 1000, 3)
        b, base = stock_plan([17,17], [17+65,17+130], 133, 1000)
        self.assertEqual(a,b)
        self.assertEqual((reads,base),(130,195))
        self.assertEqual(a[0,64],81)
        self.assertEqual(a[0,65],-1)
        self.assertNotIn((0,128),a)

    def test_different_starts_do_not_share(self):
        a, reads = plan_pair([3,4], [131,132], 129, 1000, 4)
        b, base = stock_plan([3,4], [131,132], 129, 1000)
        self.assertEqual(a,b)
        self.assertEqual(reads,base)

    def test_odd_tail_and_empty_rows(self):
        for starts,ends in (([0,0,0],[0,128,64]),([10,10,9],[10,10,9]),([7],[71])):
            a,reads = plan_pair(starts,ends,129,1000,9)
            b,base = stock_plan(starts,ends,129,1000)
            self.assertEqual(a,b)
            self.assertEqual(reads,base)

    def test_equal_length_read_bound(self):
        _, reads = plan_pair([0]*4,[1024]*4,1024,1024,7)
        _, base = stock_plan([0]*4,[1024]*4,1024,1024)
        self.assertEqual(reads*2,base)

    def test_independent_numeric_oracle(self):
        # An exact integer-valued BF16-input example. Each query's head
        # reduction is independent; sharing K cannot mix the query heads.
        gen = torch.Generator().manual_seed(2027)
        q = torch.randint(-3,4,(2,32,128),generator=gen).to(torch.float8_e4m3fn).float().bfloat16().float()
        k = torch.randint(-3,4,(130,128),generator=gen).to(torch.float8_e4m3fn).float().bfloat16().float()
        w = torch.randint(-3,4,(2,32),generator=gen).float()
        scale = torch.randint(1,4,(130,),generator=gen).float()
        def score(row, key, scales):
            return ((q[row] @ key.T).clamp_min(0)*w[row,:,None]).sum(0)*scales
        for start0,start1,n0,n1 in ((0,0,65,130),(0,1,65,129),(0,0,0,130)):
            starts=[start0,start1]; lengths=[n0,n1]
            for offset in range(0,max(lengths),TILE):
                common=k[start0+offset:start0+min(offset+TILE,max(lengths))]
                common_sc=scale[start0+offset:start0+min(offset+TILE,max(lengths))]
                for row,n in enumerate(lengths):
                    take=min(TILE,max(0,n-offset))
                    if not take:
                        continue
                    begin=starts[row]+offset
                    expected=score(row,k[begin:begin+take],scale[begin:begin+take])
                    actual=(score(row,common,common_sc)[:take] if start0==start1
                            else score(row,k[begin:begin+take],scale[begin:begin+take]))
                    self.assertTrue(torch.equal(actual.view(torch.int32),expected.view(torch.int32)))


if __name__ == '__main__':
    unittest.main()
