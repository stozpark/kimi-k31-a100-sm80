"""CPU-only NVTX and launcher policy contracts."""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import launch
import target_profiles


class TraceTests(unittest.TestCase):
    def args(self, *flags):
        return launch.parser().parse_args([
            "--layout", "4n-tp8-pp4", "--rank", "0",
            "--head", "127.0.0.1", "--model", "/model", "--draft", "/draft",
            "--text-only", *target_profiles.profile_args("spec4-marlin-qdq", 1),
            *flags])

    def test_default_off(self):
        a = self.args()
        self.assertFalse(a.marlin_trace)
        env = {"KIMI_SM80_MARLIN_TRACE": "1"}
        launch.marlin_trace_policy.apply_env(a, env)
        self.assertEqual(env, {"KIMI_SM80_MARLIN_TRACE": "0"})
        launch.command(a)

    def test_diagnostic_guard(self):
        flags = ("--graph", "eager", "--nsys-output", "/tmp/marlin", "--marlin-trace")
        a = self.args(*flags)
        launch.command(a)
        env = {}
        launch.marlin_trace_policy.apply_env(a, env)
        self.assertEqual(env, {"KIMI_SM80_MARLIN_TRACE": "1"})
        for bad in (("--graph", "decode"), ("--seqs", "2"), ("--spec", "7"),
                    ("--moe-mma",), ("--fused-kda-verify",),
                    ("--prefill-local-pair", "active"), ("--memory-report",),
                    ("--pp-layer-profile", "x"), ("--marlin-route-align",),
                    ("--mqa-pair",), ("--dsa-prep-overlap",),
                    ("--marlin-a-row-base",), ("--marlin-fp4-codec",),
                    ("--marlin-direct-reduce",), ("--marlin-router-reg",)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                launch.command(self.args(*flags, *bad))
        with self.assertRaises(ValueError):
            launch.command(self.args("--graph", "eager", "--marlin-trace"))

    def test_nvtx_balanced_and_disabled(self):
        path = ROOT / "overlay/vllm/model_executor/layers/fused_moe/experts/sm80_marlin_trace.py"
        for mode in ("0", "1"):
            calls = []
            cuda = types.ModuleType("torch.cuda")
            cuda.nvtx = types.SimpleNamespace(
                range_push=lambda name: calls.append(("push", name)),
                range_pop=lambda: calls.append(("pop",)))
            torch = types.ModuleType("torch")
            torch.cuda = cuda
            with patch.dict(os.environ, {"KIMI_SM80_MARLIN_TRACE": mode}), \
                    patch.dict(sys.modules, {"torch": torch, "torch.cuda": cuda}):
                spec = importlib.util.spec_from_file_location("trace_test", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                with module.trace_range("w13"):
                    pass
                with self.assertRaisesRegex(RuntimeError, "test"):
                    with module.trace_range("w2"):
                        raise RuntimeError("test")
            self.assertEqual(calls, [] if mode == "0" else [
                ("push", "SM80_MARLIN/w13"), ("pop",),
                ("push", "SM80_MARLIN/w2"), ("pop",)])


if __name__ == "__main__":
    unittest.main()
