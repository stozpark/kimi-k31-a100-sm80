"""No server, model weights or CUDA required."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import greedy_diag as diag


def reply(ids, prefix):
    return dict(id="mock", usage=dict(prompt_tokens=len(prefix), completion_tokens=len(ids)),
                choices=[dict(token_ids=ids, prompt_token_ids=prefix,
                              finish_reason="length", text="sample", logprobs=dict(
                                  tokens=[f"token_id:{k}" for k in ids],
                                  token_logprobs=[-0.6]*len(ids),
                                  top_logprobs=[{f"token_id:{k}": -0.6,
                                                 f"token_id:{3-k}": -0.8} for k in ids]))])


def fake(req, timeout):
    body = json.loads(req.data)
    assert req.full_url.startswith("http://127.0.0.1:")
    if req.full_url.endswith("/tokenize"):
        result = {"tokens": [4, 5]}
    elif req.full_url.endswith("/detokenize"):
        assert set(body) == {"model", "tokens"}
        result = {"prompt": "example"}
    else:
        assert body["temperature"] == 0 and body["return_token_ids"]
        ids = [1]*body["max_tokens"]
        result = reply(ids, body["prompt"])
        if body["stream"]:
            assert "logprobs" not in body
            chunks = [dict(choices=[dict(token_ids=ids[:1])]),
                      dict(choices=[dict(token_ids=ids[1:], finish_reason="length")]),
                      dict(choices=[], usage=result["usage"])]
            return io.BytesIO(("".join("data: "+json.dumps(c)+"\n\n" for c in chunks)
                               +"data: [DONE]\n\n").encode())
        if "logprobs" in body:
            assert body["return_tokens_as_token_ids"] and body["logprobs"] == 10
        else:
            result["choices"][0].pop("logprobs")
    return io.BytesIO(json.dumps(result).encode())


class TestDiagnostic(unittest.TestCase):
    @patch.object(diag, "label", side_effect=str)
    def test_first_only(self, _):
        a, b = [diag.parse_completion(reply(seq, [4]), [4], 3)
                for seq in ([1, 1, 2], [1, 2, 1])]
        summary, pairs = diag.summarize([a, b, a])
        self.assertEqual((summary["first_token_agree"], summary["sequence_agree"]), (3, 1))
        d = pairs[0]["difference"]
        self.assertEqual(d["position"], 1)
        self.assertEqual(d["rank_pairs"]["1"], [1, 2])
        self.assertAlmostEqual(d["left_margin_nat"], 0.2)
        self.assertAlmostEqual(d["gap_delta_nat"], 0.4)
        b["steps"][1]["logprobs"] = {"2": -0.6, "3": -0.8}
        d = diag.compare(a, b)
        self.assertEqual(d["logprob_status"], "MISSING_ANCHOR")
        self.assertIsNone(d["gap_delta_nat"])
        self.assertIsNone(d["right_scores"]["1"])

    def test_termination(self):
        a = dict(ids=[3], finish="stop")
        self.assertEqual(diag.compare(a, dict(ids=[3, 4], finish="length"))["kind"], "length")
        self.assertEqual(diag.compare(a, dict(ids=[3], finish="length"))["kind"], "finish")
        self.assertIsNone(diag.compare(a, a))

    def test_bad_response(self):
        for key in ("token_ids", "prompt_token_ids"):
            bad = reply([1], [4])
            bad["choices"][0][key] = [2]
            with patch.object(diag, "api", return_value=bad), self.assertRaises(ValueError):
                diag.sample([4], 1, "lp", True)

    @patch.object(diag, "label", side_effect=str)
    def test_stream_difference(self, _):
        a, b = (dict(ids=[k], finish="length") for k in (1, 2))
        self.assertEqual(diag.compare(a,b)["logprob_status"], "MISSING_LOGPROBS")

    @patch.object(diag, "urlopen", fake)
    @patch.object(diag.bench, "urlopen", fake)
    def test_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"result"
            with patch.object(sys, "argv", ["diag", str(path), "--plan", "all"]), patch("builtins.print"):
                diag.main()
                with self.assertRaises(FileExistsError):
                    diag.main()
            summary = json.loads((path/"summary.json").read_text())
            self.assertEqual(len(summary), 20)
            self.assertEqual(summary["baseline-lp"]["pairs"], 45)
            self.assertEqual(summary["baseline-stream"]["pairs"], 10)
            self.assertNotIn("decode_tps", summary["baseline-lp"])
            self.assertGreater(summary["p512-stream"]["decode_tps"], 0)
            self.assertEqual(len(list(path.glob("*/trial-*.json"))), 105)
            self.assertEqual(len(list(path.glob("*/warmup.json"))), 8)


if __name__ == "__main__":
    unittest.main()
