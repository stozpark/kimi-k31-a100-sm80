"""CPU-only dispatch and symbolic ownership tests; no CUDA execution."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "overlay/vllm/models/kimi_k3/nvidia/ops/third_party/kda/sm80_stock_cache.py"
spec = importlib.util.spec_from_file_location("sm80_stock_cache", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def ownership(heads, tile):
    grid = heads * (128 // tile)
    rows = []
    for pid in range(grid):
        iv = pid % (128 // tile)
        ih = pid // (128 // tile)
        rows.extend((ih, row) for row in range(iv * tile, (iv + 1) * tile))
    return rows


class StockVTile(unittest.TestCase):
    def test_modes(self):
        count = 0
        for supported in (False, True):
            for heads in (6, 12, 24, 48, 96, 8):
                for stock_bv in (4, 8, 16):
                    for mode in ("stock", "8", "16"):
                        expected = (int(mode) if mode != "stock" and supported
                                    and stock_bv == 4 and heads in (6, 12, 24, 48)
                                    and heads * (128 // int(mode)) >= 96 else None)
                        self.assertEqual(m.resolve_vtile(mode, supported, heads=heads,
                                                       stock_bv=stock_bv), expected)
                        if mode != "stock" and expected is None:
                            with self.assertRaises(ValueError):
                                m.resolve_vtile(mode, supported, heads=heads,
                                                stock_bv=stock_bv, explicit=True)
                        else:
                            self.assertEqual(m.resolve_vtile(mode, supported, heads=heads,
                                                           stock_bv=stock_bv, explicit=True), expected)
                        count += 1
        self.assertEqual(count, 108)
        for mode in ("0", "4", "32", "bogus"):
            with self.assertRaises(ValueError):
                m.resolve_vtile(mode, True, heads=12, stock_bv=4)

    def test_disjoint_v_rows_and_slots(self):
        # Each CTA owns V rows across all K columns and recurrence steps.
        # Check candidate partitions do not drop/duplicate rows even when
        # final state indices repeat, are invalid, or use the initial slot.
        sequences = ((1, 2, 3, 4, 5), (1, 1, 3, 3, 5),
                     (1, 0, -1, 8, 5), (5, 4, 3, 2, 1))
        cases = 0
        for heads in (6, 12, 24, 48):
            ref = ownership(heads, 4)
            self.assertEqual(len(ref), heads * 128)
            self.assertEqual(len(set(ref)), len(ref))
            for mode in ("8", "16"):
                tile = m.resolve_vtile(mode, True, heads=heads, stock_bv=4)
                if tile is None:
                    continue
                got = ownership(heads, tile)
                self.assertEqual(got, ref)
                for indices in sequences:
                    for length in range(6):
                        for accepted in range(0, 7):
                            valid_initial = (1 <= accepted <= 5 and
                                             0 < indices[accepted-1] < 8)
                            # Every row has the same ordered writes (or none).
                            writes = tuple(s for s in indices[:length] if 0 < s < 8) if valid_initial else ()
                            self.assertEqual([(row, writes) for row in got],
                                             [(row, writes) for row in ref])
                            cases += 1
        self.assertEqual(cases, 1176)


if __name__ == "__main__":
    unittest.main()
