import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench


def stream():
    return io.BytesIO(
        b'data: {"choices":[{"token_ids":[]}]}\n\n'
        b'data: {"choices":[{"token_ids":[4]}]}\n\n'
        b'data: {"choices":[{"token_ids":[5],"finish_reason":"length"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
        b'data: [DONE]\n\n'
    )


class TestBench(unittest.TestCase):
    def test_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.csv"
            args = ["bench.py", str(path), "--prompt", "3", "--output", "2", "--repeat", "1"]
            replies = [io.BytesIO(b'{"tokens":[11,12]}'), stream(), stream()]
            with patch.object(sys, "argv", args), patch.object(
                bench, "urlopen", side_effect=replies
            ) as mock, patch.object(bench.time, "perf_counter", side_effect=range(8)):
                bench.main()
            self.assertEqual(json.loads(mock.call_args.args[0].data)["prompt"], [11, 12, 11])
            rows = list(bench.csv.DictReader(path.read_text().splitlines()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["ttft_ms"]), 1000)
            self.assertEqual(float(rows[0]["decode_tps"]), 1)

    def test_invalid(self):
        for reply in [stream(), io.BytesIO(b""), io.BytesIO(b'data: {"error":"bad"}\n')]:
            with patch.object(bench, "urlopen", return_value=reply), self.assertRaises(RuntimeError):
                bench.measure([1], 2, 5)


if __name__ == "__main__":
    unittest.main()
