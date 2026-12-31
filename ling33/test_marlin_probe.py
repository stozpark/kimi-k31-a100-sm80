"""CPU-only tests for synthetic EP routing and result comparison."""

import unittest
from copy import deepcopy

import torch
from marlin_probe import block_size, check_layout, compare, digest, frozen, routes


class Probe(unittest.TestCase):
    def test_layout(self):
        for rows, b in [(1, 8), (8, 8), (2048, 48)]:
            self.assertEqual(block_size(rows), b)
            ids, em = routes(rows)
            orders = []
            for rev in [False, True]:
                layout = frozen(ids, em, b, rev)
                orders.append(check_layout(layout, ids, em, b))
                valid = layout[0][:rows].long()
                i = torch.arange(rows)
                expected = i * 8 + i % 8
                self.assertTrue(
                    torch.equal(valid, expected.flip(0) if rev else expected)
                )
                for top in [1, 8]:
                    x = torch.arange(rows * 8 // top)
                    out = torch.full((rows * 8,), -1)
                    out[valid] = x[valid // top]
                    self.assertTrue(torch.equal(out[expected], x[expected // top]))
            self.assertEqual(orders[0] == orders[1], rows == 1)

    def test_corrupt(self):
        ids, em = routes(8)
        for field in range(3):
            layout = frozen(ids, em, 8)
            layout[field][0] = 1
            with self.assertRaises(AssertionError):
                check_layout(layout, ids, em, 8)

    def test_compare(self):
        a = {
            "weights": ["q"],
            "cases": {
                "1-w2-fixed": {
                    "x": "a",
                    "router": "w",
                    "trials": [{"order": "o", "result": "r"}],
                }
            },
        }
        self.assertTrue(compare(a, a))
        for k in ["x", "router", "order", "weights", "result"]:
            b = deepcopy(a)
            c = b["cases"]["1-w2-fixed"]
            target = b if k == "weights" else c if k in c else c["trials"][0]
            target[k] = "changed"
            if k == "result":
                self.assertFalse(compare(a, b))
            else:
                with self.assertRaises(ValueError):
                    compare(a, b)

    def test_bytes(self):
        a = torch.arange(16, dtype=torch.bfloat16)
        self.assertNotEqual(digest(a), digest(a.flip(0)))


if __name__ == "__main__":
    unittest.main()
