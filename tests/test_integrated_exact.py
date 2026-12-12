"""Host-only integration contracts. No CUDA or model execution."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import launch
import target_profiles

STABLE = "71e97577c2d822fe0a1f2a3aede91a4b8ac03f73"
PREFILL = "c902dcab777a932481a6c070405a22ca5c680d0d"
NEW_ENV = {
    "KIMI_SM80_MARLIN_META_WARP": "off",
    "KIMI_SM80_PREFILL_COMPACT_CERTIFICATE": "0",
    "KIMI_SM80_MARLIN_SCALE_REUSE": "off",
    "KIMI_SM80_MARLIN_TAIL_LOAD": "off",
    "KIMI_SM80_MARLIN_A_ROW_BASE": "off",
    "KIMI_SM80_MARLIN_FP4_CODEC": "off",
    "KIMI_SM80_MARLIN_DIRECT_REDUCE": "off",
    "KIMI_SM80_MARLIN_ROUTER_REG": "off",
    "KIMI_SM80_MARLIN_TRACE": "0",
    "KIMI_SM80_MARLIN_FUSED_PREP": "0",
    "KIMI_SM80_KDA_STATE_CACHE": "stock",
    "KIMI_SM80_KDA_STOCK_STATE_CACHE": "stock",
    "KIMI_SM80_KDA_STOCK_VTILE": "stock",
    "KIMI_SM80_DSA_PREP_OVERLAP": "0",
    "KIMI_SM80_LATENT_AR_NORM": "0",
}
DECODE = [
    ["--fused-kda-verify", "--kda-state-cache", "stream-store"],
    ["--pack-dsa", "--dsa-prep-overlap"],
    ["--marlin-route-align", "--marlin-fused-prep"],
    ["--tp-ar", "custom", "--ar-algo", "1stage", "--latent-ar-norm"],
    ["--marlin-meta-warp"],
    ["--marlin-scale-reuse"],
    ["--marlin-tail-load"],
    ["--marlin-a-row-base"],
    ["--marlin-fp4-codec"],
    ["--marlin-direct-reduce"],
    ["--marlin-router-reg"],
    ["--kda-stock-state-cache", "stream-store"],
    ["--kda-stock-vtile", "8"],
]


def git_file(ref, path):
    return subprocess.check_output(
        ["git", "show", ref + ":" + path], cwd=ROOT, text=True)


def load_launch(ref):
    m = types.ModuleType("reference_launch_" + ref[:7])
    exec(compile(git_file(ref, "scripts/launch.py"), m.__name__, "exec"), m.__dict__)
    return m


def capture(module, argv):
    verify = types.ModuleType("verify_runtime")
    verify.check_overlay = lambda: None
    verify.check_gpu = lambda: None
    # Mock final exec, not the launcher or its actual environment-building code.
    with patch.dict(sys.modules, {"verify_runtime": verify}), \
            patch.dict(os.environ, {"VLLM_ENABLE_STARTUP_PLAN": "1",
                                   **{k: "stale" for k in NEW_ENV}}, clear=True), \
            patch.object(sys, "argv", ["launch.py", *argv, "--run"]), \
            patch.object(os, "execvpe") as execute, \
            contextlib.redirect_stdout(io.StringIO()):
        module.main()
        execute.assert_called_once()
        _, cmd, env = execute.call_args.args
        return cmd, env


class Integration(unittest.TestCase):
    def argv(self, model="/model", draft="/draft", layout="4n-tp8-pp4", rank=0):
        pp = "24,23,23,23" if layout == "4n-tp8-pp4" else "31,31,31"
        return ["--layout", layout, "--rank", str(rank), "--head", "127.0.0.1",
                "--iface", "lo", "--model", model, "--draft", draft,
                "--text-only", "--context", "1048576", "--mem", "0.96",
                "--pp-layers", pp, "--pp-static", "off",
                *target_profiles.profile_args("spec4-marlin-qdq", 1)]

    def test_new_decode_opts_default_off(self):
        a = launch.parser().parse_args(self.argv())
        self.assertEqual(a.kda_state_cache, "stock")
        self.assertEqual(a.kda_stock_state_cache, "stock")
        self.assertEqual(a.kda_stock_vtile, "stock")
        self.assertFalse(a.dsa_prep_overlap or a.marlin_fused_prep or a.latent_ar_norm)
        self.assertFalse(a.marlin_meta_warp or a.marlin_scale_reuse or a.marlin_tail_load
                         or a.marlin_a_row_base or a.marlin_fp4_codec
                         or a.marlin_direct_reduce or a.marlin_router_reg)
        self.assertEqual(a.prefill_shard, "off")
        self.assertFalse(a.prefill_compact_certificate)
        self.assertEqual(a.prefill_local_pair, "off")
        self.assertEqual(a.kda_prefill_plan, "off")
        self.assertEqual(a.pp_static, "off")
        self.assertFalse(a.moe_mma or a.fused_moe or a.fused_kda_verify)

    def test_reference_command_and_environment(self):
        stable, prefill = load_launch(STABLE), load_launch(PREFILL)
        # The pinned stable profile must be identical, not inferred from its name.
        self.assertEqual((ROOT/"scripts/target_profiles.py").read_text(),
                         git_file(STABLE, "scripts/target_profiles.py"))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("model", "draft"):
                p = Path(tmp)/name
                p.mkdir()
                (p/"config.json").write_text("{}")
            for layout, ranks in (("3n-tp8-pp3", 3), ("4n-tp8-pp4", 4)):
                for rank in range(ranks):
                    argv = self.argv(str(Path(tmp)/"model"), str(Path(tmp)/"draft"),
                                     layout, rank)
                    sc, se = capture(stable, argv)
                    pc, pe = capture(prefill, argv)
                    ic, ie = capture(launch, argv)
                    self.assertEqual(ic, pc)
                    self.assertEqual(ic, sc)
                    self.assertEqual({k: ie[k] for k in NEW_ENV}, NEW_ENV)
                    self.assertEqual({k:v for k,v in ie.items() if k not in NEW_ENV},
                                     {k:v for k,v in pe.items() if k not in NEW_ENV})
                    # Check existing stable settings, ignoring new experimental env keys.
                    self.assertEqual({k: ie.get(k) for k in se if k not in NEW_ENV},
                                     {k:v for k,v in se.items() if k not in NEW_ENV})

    def test_independent_decode_options(self):
        for flags in DECODE:
            with self.subTest(flags=flags):
                launch.command(launch.parser().parse_args(self.argv()+flags))

    def test_stock_kda_cache_policy(self):
        for mode in ("stream-store", "stream-rw"):
            flags = ["--kda-stock-state-cache", mode]
            launch.command(launch.parser().parse_args(self.argv()+flags))
            for other in (["--fused-kda-verify"], ["--graph", "eager"],
                          ["--mla-splits", "4"], ["--seqs", "2"],
                          ["--spec", "7"], ["--layout", "4n-tp16-pp2"]):
                with self.subTest(mode=mode, other=other), self.assertRaises(ValueError):
                    launch.command(launch.parser().parse_args(self.argv()+flags+other))


    def test_stock_kda_vtile_policy(self):
        for tile in ("8", "16"):
            flags = ["--kda-stock-vtile", tile]
            launch.command(launch.parser().parse_args(self.argv()+flags))
            for other in (["--kda-stock-state-cache", "stream-rw"],
                          ["--fused-kda-verify"], ["--graph", "eager"],
                          ["--mla-splits", "4"], ["--seqs", "2"],
                          ["--spec", "7"], ["--layout", "4n-tp16-pp2"]):
                with self.subTest(tile=tile, other=other), self.assertRaises(ValueError):
                    launch.command(launch.parser().parse_args(self.argv()+flags+other))

    def test_compact_certificate_policy(self):
        flags = ["--prefill-shard", "guarded-rows", "--prefill-compact-certificate"]
        launch.command(launch.parser().parse_args(self.argv()+flags))
        for other in (["--prefill-dynamic-certificate"],
                      ["--prefill-score-block", "8192"],
                      ["--prefill-shard", "guarded"],
                      ["--prefill-shard", "off"],
                      ["--marlin-tail-load"]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                launch.command(launch.parser().parse_args(self.argv()+flags+other))
        with self.assertRaises(ValueError):
            launch.command(launch.parser().parse_args(self.argv()+["--prefill-compact-certificate"]))

    def test_mixed_candidates_rejected(self):
        for i, flags in enumerate(DECODE):
            for other in DECODE[i+1:]:
                with self.subTest(flags=flags, other=other), self.assertRaises(ValueError):
                    launch.command(launch.parser().parse_args(self.argv()+flags+other))
            for other in (["--prefill-local-pair", "active"],
                          ["--prefill-shard", "guarded-rows"],
                          ["--prefill-paged-kv", "guarded"],
                          ["--c1-indexer-workspace"], ["--memory-report"],
                          ["--moe-mma"], ["--spec", "7"]):
                with self.subTest(flags=flags, other=other), self.assertRaises(ValueError):
                    launch.command(launch.parser().parse_args(self.argv()+flags+other))

if __name__ == "__main__":
    unittest.main()
