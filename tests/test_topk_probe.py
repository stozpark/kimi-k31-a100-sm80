"""No GPU or installed vLLM required. Run from repo root with PYTHONPATH=.:overlay."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import launch, topk_probe as client
from vllm.v1.attention.ops.sm80_topk_probe import Trial, canonicalize_


class Probe(unittest.TestCase):
    def test_sort(self):
        x = torch.randint(-2, 128, (259, 2050), dtype=torch.int32)
        x[0].fill_(-1)
        x[1, :6] = torch.tensor([9, -1, 2, 9, -1, 0])
        original = x.clone()
        canonicalize_(x[:, :2048])
        self.assertTrue(torch.equal(x[:, 2048:], original[:, 2048:]))
        for old, new in zip(original[:, :2048], x[:, :2048]):
            self.assertTrue(torch.equal(old[old >= 0].sort().values, new[old >= 0]))
            self.assertTrue(torch.equal(old[old < 0], new[old < 0]))
        saved = x.clone()
        canonicalize_(x[:, :2048])
        self.assertTrue(torch.equal(x, saved))

    def test_flags(self):
        base = ("--layout 4n-tp8-pp4 --rank 0 --head h --model m --text-only --seqs 1 "
                "--prefill-shard guarded-rows --prefill-key-reuse --graph decode").split()
        def render(extra):
            return launch.command(launch.parser().parse_args(base + extra.split()))
        render("--sort-prefill-topk")
        render("--topk-probe /shared --spec 4 --experimental-spec-pp --draft d")
        render("--topk-probe /shared --spec 0")
        for flags in ("--prefix", "--seqs 2", "--sort-prefill-topk", "--prefill-shard off",
                      "--prefill-long-context-only", "--spec 3"):
            with self.assertRaises(ValueError):
                render("--topk-probe /shared " + flags)

    def test_modes(self):
        tp = SimpleNamespace(rank_in_group=0, broadcast_object=lambda x, src: x)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertFalse(Trial(d,4,tp).active)
            for i, mode in enumerate("ABCDEF"):
                token = f"{i:032x}"
                (root/"active").write_text(token+" "+mode)
                trial = Trial(d, 0 if mode == "F" else 4, tp)
                self.assertEqual(trial.shard != "off", mode not in "AD")
                self.assertEqual(trial.reuse, mode in "CEF")
                trial.sharded = mode not in "AD"
                trial.stock = not trial.sharded
                x = torch.tensor([[7,-1,2,3]], dtype=torch.int32)
                with patch("torch.distributed.get_rank", return_value=0):
                    trial.finish(x, "layer", 8192)
                self.assertEqual(x.tolist()[0], [2,-1,3,7] if mode in "DEF" else [7,-1,2,3])
                rec = json.loads((root/f"{token}.0.json").read_text())
                self.assertEqual(rec["published"] != rec["ordered"], mode in "DEF")
            with self.assertRaises(RuntimeError):
                Trial(d,4,tp)

    def test_schedule(self):
        for seq, expected in (("aaa","CCC"), ("abab","CCEE"), ("aabccc","CCCEEE")):
            calls = []
            def take(mode):
                calls.append(mode)
                return dict(tokens=[seq[len(calls)-1]], top=[{"a":-1,"b":-2}], samples=[])
            client.schedule(SimpleNamespace(arms=None,gap_trigger=.02), take)
            self.assertEqual("".join(calls),expected)

    def test_prefix(self):
        a = dict(tokens=["p","a","b"], top=[{},{"a":-1.85,"b":-1.94},{}], samples=[])
        b = dict(tokens=["p","b","a"], top=[{},{"a":-1.97,"b":-1.81},{}], samples=[])
        result = client.compare([a,b])
        self.assertEqual(result["first_split"], 2)
        self.assertAlmostEqual(result["gap_span_nat"], .25)

    def test_margin_only(self):
        runs = [dict(tokens=["a"],top=[{"a":-1,"b":x}],samples=[]) for x in (-1.5,-1.8)]
        self.assertTrue(client.unstable(runs,.02))
        self.assertFalse(client.unstable(runs,.5))

    def test_client(self):
        with tempfile.TemporaryDirectory() as d:
            a = SimpleNamespace(root=Path(d),pp=4)
            def mock_request(a, ids):
                token, mode = (a.root/"active").read_text().split()
                for i in range(32):
                    (a.root/f"{token}.{i}.json").write_text(json.dumps(dict(
                        rank=i, mode=mode, spec=4, shard=True, reuse=True)))
                return {"tokens":["token_id:3"]}
            with patch.object(client, "request", mock_request):
                self.assertEqual(len(client.run_one(a, [], "C")["samples"]),32)
            with patch.object(client, "request", side_effect=ValueError):
                with self.assertRaises(ValueError):
                    client.run_one(a, [], "E")
            self.assertFalse((a.root/"active").exists())
