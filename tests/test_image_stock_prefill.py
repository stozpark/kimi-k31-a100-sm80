import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


route = module("overlay/vllm/v1/attention/ops/sm80_mm_route.py")
launch = module("scripts/launch.py")


def step(key, mm=None, seen=0):
    new = [] if mm is None else [NS(req_id=key, mm_features=mm,
                                    num_computed_tokens=seen, prompt_token_ids=[1])]
    return NS(num_scheduled_tokens={key: 1}, scheduled_new_reqs=new,
              finished_req_ids=set(), scheduled_encoder_inputs={})


class TestImageStock(unittest.TestCase):
    def test_chunks(self):
        r = route.TextRoute()
        for s, expected in [(step("a"), False), (step("a", []), True),
                            (step("a"), True), (step("b", [object()]), False),
                            (step("b"), False), (step("c", [], 5), False),
                            (step("d", []), True)]:
            self.assertEqual(r.select(s), expected)
        s = step("d")
        s.finished_req_ids.add("d")
        self.assertFalse(r.select(s))

    def test_unknown(self):
        for k, v in [("prompt_embeds", object()), ("mm_features", None),
                     ("prompt_token_ids", None)]:
            s = step("a", [])
            setattr(s.scheduled_new_reqs[0], k, v)
            self.assertFalse(route.TextRoute().select(s))
        s = step("a", [])
        s.scheduled_encoder_inputs = {"a": [0]}
        self.assertFalse(route.TextRoute().select(s))
        s = step("a", [])
        s.num_scheduled_tokens["b"] = 4
        self.assertFalse(route.TextRoute().select(s))

    def test_scope(self):
        with self.assertRaises(RuntimeError), route.route_scope(True):
            self.assertTrue(route.text_prefill.get())
            raise RuntimeError()
        self.assertFalse(route.text_prefill.get())

    def test_launch(self):
        opts = ("--layout 4n-tp8-pp4 --head localhost --rank 0 --model dummy "
                "--graph decode --prefill-shard guarded-rows --prefill-key-reuse "
                "--spec 4 --draft dummy --experimental-spec-pp --pack-dsa "
                "--fused-markov --marlin-situ-qdq --seqs 1 ").split()
        def render(extra):
            return launch.command(launch.parser().parse_args(opts + extra.split()))
        flag = "--image-stock-prefill"
        self.assertNotIn("--language-model-only", render(flag))
        self.assertIn("--language-model-only", render("--text-only"))
        self.assertIn("--enable-prefix-caching", render(flag+" --prefix"))
        for extra in ["", flag+" --text-only", flag+" --seqs 2",
                      flag+" --prefill-shard shadow", flag+" --tp-indexer-shard rows"]:
            with self.assertRaises(ValueError):
                render(extra)
        render("--text-only --graph eager --pp-layer-profile test --pp-profile-phase decode --decode-components")
        with self.assertRaises(ValueError):
            render("--text-only --decode-components")
        for mode in ("off", "rows-guarded", "context-merge-balanced-offset"):
            render("--text-only --tp-indexer-shard "+mode)
        render(flag+" --image-route-stats")
        render("--text-only --tp-indexer-shard context-merge-balanced-offset --decode-direct-select")
        for option in ("--decode-direct-select", "--image-route-stats"):
            with self.assertRaises(ValueError):
                render("--text-only "+option)

    def test_window_report(self):
        events = []
        def report(enabled, counts):
            events.append((enabled, counts))
        with route.route_scope(True, report):
            route.count_window("attempted")
            with route.route_scope(False, report):
                route.count_window("stock")
            route.count_window("handled")
        with route.route_scope(False, report):
            pass
        self.assertEqual(events, [
            (False, dict(stock=1, attempted=0, handled=0, paged=0)),
            (True, dict(stock=0, attempted=1, handled=1, paged=0))])

    def test_fast_image_chunks(self):
        r = route.TextRoute()
        feature = NS(modality="image", data=None)
        for count in (1, 2):
            s = step("img", [feature]*count)
            s.scheduled_encoder_inputs = {"img": list(range(count))}
            self.assertFalse(route.TextRoute().select(s))
            self.assertTrue(r.select(s, True))
            self.assertTrue(r.image)
            self.assertTrue(r.select(step("img"), True))
            self.assertFalse(r.select(step("other"), True))
            self.assertTrue(r.select(step("txt", []), True))
            self.assertFalse(r.image)
        for features in ([feature, NS(modality="video")], [object()], [NS(modality="audio")]):
            self.assertFalse(r.select(step("img", features), True))
        self.assertFalse(r.select(step("img", [feature], 100), True))
        bad = step("img", [feature])
        bad.scheduled_encoder_inputs = {"other":[0]}
        self.assertFalse(r.select(bad, True))

    def test_fast_launch(self):
        base = ("--layout 4n-tp8-pp4 --head localhost --model dummy --seqs 1 "
                "--spec 4 --draft dummy --experimental-spec-pp --marlin-situ-qdq "
                "--pack-dsa --fused-markov --image-fast-prefill --image-route-stats ")
        for rank in range(4):
            for mode, graph in (("guarded","decode"),("shadow","eager")):
                args = base + f"--rank {rank} --graph {graph} --prefill-shard {mode}-rows "
                for paged in ("", "--prefill-paged-kv "+mode):
                    flags = args+"--prefill-key-reuse "+paged
                    cmd = launch.command(launch.parser().parse_args(flags.split()))
                    self.assertNotIn("--language-model-only", cmd)
        for opt in ("", "--prefill-key-reuse --image-stock-prefill",
                    "--prefill-key-reuse --text-only", "--prefill-key-reuse --prefill-direct-bf16",
                    "--prefill-key-reuse --graph decode", "--prefill-key-reuse --seqs 2"):
            with self.assertRaises(ValueError):
                launch.command(launch.parser().parse_args((args+opt).split()))
