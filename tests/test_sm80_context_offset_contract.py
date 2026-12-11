"""CPU arithmetic contract, independent of the CUDA/Triton implementation."""
import math
import random
import unittest


def plan_reference(ends, cap, page, rank, world=8):
    """Mirror the public plan contract, not Triton execution."""
    ends = [min(max(x, 0), cap) for x in ends]
    align = math.lcm(page, 64)
    width = math.ceil(cap / (world * align)) * align
    span = math.ceil(max(ends) / (world * align)) * align
    start = span * rank
    local = [min(max(x - start, 0), span) for x in ends]
    return ends, start, local, width


class OffsetContract(unittest.TestCase):
    def test_disjoint_coverage(self):
        for page in (32, 64, 96, 128, 640):
            for cap in (32771, 262147, 1048576):
                for longest in (0, 1, 2048, 32768, cap - 1, cap, cap + 23):
                    lengths = [max(0, longest - 4 + i) for i in range(5)]
                    plans = [plan_reference(lengths, cap, page, r) for r in range(8)]
                    for row, end in enumerate(plans[0][0]):
                        cursor = 0
                        for _, start, local, width in plans:
                            self.assertEqual(start % math.lcm(page, 64), 0)
                            self.assertLessEqual(local[row], width)
                            if local[row]:
                                self.assertEqual(start, cursor)
                                cursor += local[row]
                        self.assertEqual(cursor, end)

    def test_causal_layout(self):
        for batch, n in ((1, 1), (1, 5), (2, 3), (8, 1)):
            lens = [1 + 4096 * b for b in range(batch)]
            explicit = [max(0, x - (n - 1 - t)) for x in lens for t in range(n)]
            for rank in range(8):
                got = plan_reference([x - (n - 1 - t) for x in lens for t in range(n)],
                                     1048576, 64, rank)
                self.assertEqual(got, plan_reference(explicit, 1048576, 64, rank))

    def test_address_identity_and_invalid_pages(self):
        rng = random.Random(2027)
        for page in (32, 64, 96, 128, 640):
            for _ in range(40):
                cap = rng.randrange(1, 1048577)
                end = rng.randrange(cap + 1)
                # Deliberately short and non-monotonic page table.
                table = [rng.randrange(-1, 64) for _ in range(rng.randrange(1, 512))]
                for rank in range(8):
                    _, start, local, _ = plan_reference([end], cap, page, rank)
                    if not local[0]:
                        continue
                    old = table[start // page:]
                    for pos in (0, local[0] - 1, rng.randrange(local[0])):
                        local_page, in_page = divmod(pos, page)
                        global_page, global_offset = divmod(start + pos, page)
                        self.assertEqual(global_page, start // page + local_page)
                        self.assertEqual(in_page, global_offset)
                        a = old[local_page] if local_page < len(old) else -1
                        b = table[global_page] if global_page < len(table) else -1
                        self.assertEqual(a, b)

    def test_padding_and_score_bits(self):
        for start in (0, 64, 4096, 917504):
            for local_id in (-1, 0, 1, 2047):
                for raw in (0, 0x80000000, 0x00000001, 0x7F800000, 0x7FC00001):
                    packet = (local_id + start if local_id >= 0 else -1, raw)
                    if local_id >= 0:
                        self.assertEqual(packet[0] - start, local_id)
                    else:
                        self.assertLess(packet[0] - start, 0)
                    self.assertEqual(packet[1], raw)

    def test_length_change_at_fixed_capacity(self):
        for rank in range(8):
            a = plan_reference([32764, 32768], 1048576, 64, rank)
            b = plan_reference([1048572, 1048576], 1048576, 64, rank)
            self.assertEqual(a[3], b[3])
            self.assertEqual(a[1], rank * 4096)
            self.assertEqual(b[1], rank * 131072)
            self.assertEqual(a[2][-1], 4096)
            self.assertEqual(b[2][-1], 131072)


if __name__ == '__main__':
    unittest.main()
