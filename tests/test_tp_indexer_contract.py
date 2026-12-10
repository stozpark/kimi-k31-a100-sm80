"""CPU contract tests; import only the candidate's tensor/shape logic."""
import importlib.util
import pathlib
import unittest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "tp_indexer", ROOT / "overlay/vllm/v1/attention/ops/sm80_tp_indexer.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Contract(unittest.TestCase):
    def test_page_and_tile_alignment(self):
        for n in (1, 4096, 32771, 1048576):
            for page in (32, 64, 96, 192, 640, 4096):
                w = m.shard_width(n, page, 8)
                self.assertEqual(w % page, 0)
                self.assertEqual(w % 64, 0)
                self.assertGreaterEqual(w * 8, n)
                self.assertLess(w * 8 - n, 8 * __import__("math").lcm(page, 64))

    def test_native_causal_lengths(self):
        self.assertEqual(m.row_ends(torch.tensor([10], dtype=torch.int32), 1, 5).tolist(),
                         [6, 7, 8, 9, 10])
        self.assertEqual(m.row_ends(torch.tensor([2], dtype=torch.int32), 1, 5).tolist(),
                         [0, 0, 0, 1, 2])
        self.assertEqual(m.row_ends(torch.tensor([[3, 9, 12]], dtype=torch.int32), 1, 3).tolist(),
                         [3, 9, 12])

    def test_owned_row_matches_original_causal_lengths(self):
        for batch, width in ((1, 1), (1, 5), (2, 3), (5, 1)):
            native = torch.arange(batch, dtype=torch.int32) * 7 + 2
            per_row = (native[:, None] -
                       torch.arange(width - 1, -1, -1, dtype=torch.int32))
            for lens in (native, per_row):
                full = m.row_ends(lens, batch, width)
                for row in range(batch * width):
                    self.assertTrue(torch.equal(
                        m.owned_row_end(lens, batch, width, row), full[row:row+1]))
        with self.assertRaises(ValueError):
            m.owned_row_end(torch.tensor([7], dtype=torch.int32), 1, 5, 5)

    def test_gather_preserves_global_columns_and_rows(self):
        for rows in (1, 3, 5, 8):
            for n in (123, 512, 1025):
                w = m.shard_width(n, 64, 8)
                full = torch.arange(rows*8*w, dtype=torch.float32).reshape(rows, 8*w)
                local = torch.cat([full[:, r*w:(r+1)*w] for r in range(8)], dim=0)
                out = m.join_context_scores(local, rows, 8, n)
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.equal(out, full[:, :n]))

    def test_unique_cutoff_certificate(self):
        # Validate the mathematical certificate independently of CUDA.
        import itertools
        for scores in ([4., 3., 2., 1.], [4., 3., 3., 1.],
                       [4., 4., 3., 1.], [-0., 0., -1., -2.]):
            for k in range(1, len(scores)):
                target = sorted(scores, reverse=True)[:k]
                sets = [ids for ids in itertools.combinations(range(len(scores)), k)
                        if sorted((scores[i] for i in ids), reverse=True) == target]
                for ids in itertools.combinations(range(len(scores)), k):
                    pivot = min(scores[i] for i in ids)
                    certified = sum(s >= pivot for s in scores) == k
                    self.assertEqual(certified, len(sets) == 1 and ids == sets[0])

    def test_e4m3_direct_bf16_all_codes(self):
        # Integer formula mirrored from Triton; compare finite BF16 bits
        # and signed zero to the independent torch FP8 decoder.
        raw = torch.arange(256, dtype=torch.int32)
        mag = raw & 127
        normal = (mag << 4) + 0x3C00
        sub = torch.where(mag >= 4, 0x3B80 + (mag << 5),
                          torch.where(mag >= 2, 0x3B00 + (mag << 6),
                                      torch.where(mag == 1, 0x3B00, 0)))
        bits = (torch.where(mag == 127, 0x7FC0, torch.where(mag < 8, sub, normal))
                | ((raw & 128) << 8)).to(torch.int16)
        ref = raw.to(torch.uint8).view(torch.float8_e4m3fn).float().to(torch.bfloat16)
        finite = mag != 127
        self.assertTrue(torch.equal(bits[finite], ref.view(torch.int16)[finite]))
        self.assertTrue(torch.isnan(bits.view(torch.bfloat16)[~finite]).all())

    def test_context_partition_causal_clipping(self):
        for n in (32771, 1048576):
            w = m.shard_width(n, 64, 8)
            for end in (0, 1, 2048, w-1, w+2, n):
                lengths = [max(0, min(w, end-r*w)) for r in range(8)]
                self.assertEqual(sum(lengths), end)

if __name__ == "__main__":
    unittest.main()
