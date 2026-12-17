"""CPU-only regression cases for stock-relative next-token drift screening."""
import importlib.util
import json
import pathlib
import tempfile
import unittest

P = pathlib.Path(__file__).resolve().parents[1] / "scripts/stock_delta.py"
spec = importlib.util.spec_from_file_location("stock_delta", P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class StockDelta(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = pathlib.Path(self.tmp.name) / "a"
        self.b = pathlib.Path(self.tmp.name) / "b"
        self.params = dict(model="kimi", temperature=0, max_tokens=1, n=1,
                           seed=2027, logprobs=20, add_special_tokens=False,
                           return_tokens_as_token_ids=True)

    def write(self, path, arm, samples, *, prefix=(1, 2), control="same"):
        rows = []
        for i, scores in enumerate(samples):
            rows.append(dict(schema=1, arm=arm, case="test", trial=i,
                control_id=control, run_id=arm, matrix={"cases":{"test":m.digest(prefix)},"repeats":len(samples)},
                prompt_sha256=m.digest(prefix),
                prompt_tokens=len(prefix), params=self.params,
                selected=max(scores, key=scores.get), logprobs=scores))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def compare(self, a, b, **kwargs):
        self.write(self.a, "stock", a)
        self.write(self.b, "candidate", b)
        return m.compare(self.a, self.b, **kwargs)

    def test_identical_and_existing_variance(self):
        a = [{"1": -.4, "2": -1.7, "3": -2.}] * 3 + [{"1": -.42, "2": -1.65, "3": -2.1}] * 2
        r = self.compare(a, a)
        self.assertEqual(r["status"], "NO_EXCESS_OBSERVED")
        self.assertEqual(r["cases"]["test"]["stock_aa"]["pairs"], 10)
        self.assertEqual(r["cases"]["test"]["stock_candidate_ab"]["pairs"], 25)

    def test_no_new_top1_but_extra_logprob_error(self):
        a = [{"1": -.4, "2": -1.7, "3": -2.}] * 5
        b = [{"1": -.4, "2": -1.7, "3": -2.2}] * 5
        self.assertEqual(self.compare(a, b)["status"], "EXCEEDS_OBSERVED_AA")
        self.assertEqual(self.compare(a, b, margin_nat=.21)["status"], "NO_EXCESS_OBSERVED")

    def test_candidate_new_top1(self):
        a = [{"1": -.4, "2": -1.7}] * 5
        b = [{"1": -1.7, "2": -.4}] * 5
        r = self.compare(a, b)
        self.assertEqual(r["status"], "EXCEEDS_OBSERVED_AA")
        self.assertEqual(r["cases"]["test"]["novel_candidate_top1"], ["2"])

    def test_stock_top1_flips_not_automatically_failure(self):
        a = [{"1": -.65, "2": -.75}] * 3 + [{"1": -.75, "2": -.65}] * 2
        # Cross-arm pair mismatch fraction differs from within-arm fraction
        # at finite N; this matched distribution has no excess.
        self.assertEqual(self.compare(a, a)["status"], "NO_EXCESS_OBSERVED")

    def test_insufficient_repeats(self):
        a = [{"1": -.4, "2": -1.7}] * 2
        self.assertEqual(self.compare(a, a)["status"], "INCONCLUSIVE")

    def test_missing_anchor(self):
        # Stock and candidate share token 1, but truncation hides the anchor.
        a = [{"1": -.4, "2": -1.7}] * 3 + [{"1": -.4, "3": -1.7}] * 2
        r = self.compare(a, a)
        self.assertEqual(r["status"], "INCONCLUSIVE")
        self.assertIn("missing_anchor_logprobs", r["cases"]["test"]["incomplete"])

    def test_metadata_and_prefix_mismatch(self):
        a = [{"1": -.4, "2": -1.7}] * 5
        self.write(self.a, "stock", a)
        self.write(self.b, "candidate", a, prefix=(1, 3))
        with self.assertRaisesRegex(ValueError, "prefix mismatch"):
            m.compare(self.a, self.b)
        self.write(self.b, "candidate", a, control="different")
        with self.assertRaisesRegex(ValueError, "control"):
            m.compare(self.a, self.b)

    def test_duplicate_and_partial_capture(self):
        a = [{"1": -.4, "2": -1.7}] * 5
        self.write(self.a, "stock", a)
        self.write(self.b, "candidate", a[:-1])
        with self.assertRaisesRegex(ValueError, "trial indices"):
            m.compare(self.a, self.b)
        self.write(self.b, "candidate", a)
        self.b.write_text("\n".join(self.b.read_text().splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete capture matrix"):
            m.compare(self.a, self.b)
        self.write(self.b, "candidate", a)
        self.b.write_text(self.b.read_text() + self.b.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            m.compare(self.a, self.b)

    def test_response_token_ids(self):
        r = dict(usage={"prompt_tokens": 2, "completion_tokens": 1},
                 choices=[{"logprobs": {"tokens": ["token_id:1"],
                  "token_logprobs": [-.4],
                  "top_logprobs": [{"token_id:1": -.4, "token_id:2": -1.7}]}}])
        self.assertEqual(m.parse_response(r, 2), ("1", {"1": -.4, "2": -1.7}))
        with self.assertRaisesRegex(ValueError, "prompt token count"):
            m.parse_response(r, 3)
        r["choices"][0]["logprobs"]["tokens"] = ["word"]
        with self.assertRaisesRegex(ValueError, "token_id"):
            m.parse_response(r, 2)


if __name__ == "__main__":
    unittest.main()
