"""CPU grid/index contract tests, not execution of Triton or Marlin."""
import itertools
import unittest


def schedule(m, k):
    q_tiles = (k + 511) // 512
    return [((i, j), "qdq" if j < q_tiles else
             "align" if i == 0 else "idle")
            for i in range((m + 3) // 4) for j in range(q_tiles + 1)]


class PrepContract(unittest.TestCase):
    def test_grid_exactly_one_alignment_and_stock_qdq(self):
        for m, k in itertools.product(range(1, 9), range(32, 8193, 32)):
            launches = schedule(m, k)
            got = [p for p, branch in launches if branch == "qdq"]
            expected = list(itertools.product(range((m + 3) // 4),
                                              range((k + 511) // 512)))
            self.assertEqual(got, expected)
            self.assertEqual(sum(branch == "align" for _, branch in launches), 1)
            self.assertEqual(sum(branch == "idle" for _, branch in launches),
                             (m + 3) // 4 - 1)

    def test_masked_qdq_coverage(self):
        for m, k in itertools.product(range(1, 9), (32, 480, 512, 544, 1536, 8192)):
            covered = set()
            for (i, j), branch in schedule(m, k):
                if branch != "qdq":
                    continue
                for row in range(4 * i, min(m, 4 * i + 4)):
                    for col in range(512 * j, min(k, 512 * j + 512), 32):
                        self.assertNotIn((row, col), covered)
                        covered.add((row, col))
            self.assertEqual(covered, set(itertools.product(range(m), range(0, k, 32))))

    def test_block_selection_unchanged(self):
        # Eligibility C < E implies the stock selector picks block M=8.
        for m, r in itertools.product(range(1, 9), range(1, 17)):
            c = m * r
            for e in (c + 1, 160, 896, 65536):
                if c < e:
                    b = next(b for b in (8, 16, 32, 48, 64) if m * r / e / b < .9)
                    self.assertEqual(b, 8)

    def test_route_capacity(self):
        # For any valid expert grouping, padded capacity <= C*8.
        for c in range(1, 129):
            for group_size in range(1, c + 1):
                groups = [group_size] * (c // group_size)
                if c % group_size:
                    groups.append(c % group_size)
                padded = sum((n + 7) // 8 * 8 for n in groups)
                self.assertLessEqual(padded, c * 8)
                self.assertEqual(padded % 8, 0)


if __name__ == "__main__":
    unittest.main()
