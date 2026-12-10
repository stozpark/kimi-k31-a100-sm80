import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import exact_decode_policy as policy


def args(**kw):
    base = dict(kda_state_cache="stock", dsa_prep_overlap=False,
                fused_kda_verify=True, spec=4, seqs=1, text_only=True,
                graph="decode", fusion_plan=None, pack_dsa=True, ep=False,
                tp_indexer_shard="off", mqa_pair=False, pp_static="off")
    return SimpleNamespace(**(base | kw))


class PolicyTest(unittest.TestCase):
    def test_defaults(self):
        a = args()
        policy.validate(a, 8, 4)
        env = {"VLLM_ENABLE_STARTUP_PLAN": "1"}
        policy.apply_env(a, env)
        self.assertEqual(env["VLLM_ENABLE_STARTUP_PLAN"], "1")
        self.assertEqual(env["KIMI_SM80_KDA_STATE_CACHE"], "stock")
        self.assertEqual(env["KIMI_SM80_DSA_PREP_OVERLAP"], "0")

    def test_kda_valid(self):
        for mode in ("stream-store", "stream-rw"):
            for pp in (3, 4):
                a = args(kda_state_cache=mode)
                policy.validate(a, 8, pp)
                env = {}
                policy.apply_env(a, env)
                self.assertEqual(env["KIMI_SM80_KDA_STATE_CACHE"], mode)
                self.assertEqual(env["VLLM_ENABLE_STARTUP_PLAN"], "0")
                self.assertEqual(env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"], "1")

    def test_kda_rejects_unqualified_modes(self):
        for bad in (dict(fused_kda_verify=False), dict(spec=0), dict(seqs=2),
                    dict(text_only=False), dict(graph="eager"), dict(fusion_plan="old.json")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.validate(args(kda_state_cache="stream-store", **bad), 8, 4)
        for tp, pp in ((16, 2), (8, 1), (8, 2)):
            with self.assertRaises(ValueError):
                policy.validate(args(kda_state_cache="stream-rw"), tp, pp)

    def test_dsa_valid(self):
        for pp in (3, 4):
            a = args(dsa_prep_overlap=True)
            policy.validate(a, 8, pp)
            env = {}
            policy.apply_env(a, env)
            self.assertEqual(env["KIMI_SM80_DSA_PREP_OVERLAP"], "1")
            self.assertEqual(env["VLLM_ENABLE_STARTUP_PLAN"], "0")
            self.assertEqual(env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"], "1")

    def test_dsa_rejects_unqualified_modes(self):
        for bad in (dict(pack_dsa=False), dict(spec=0), dict(seqs=2),
                    dict(text_only=False), dict(graph="eager"), dict(ep=True),
                    dict(tp_indexer_shard="context-merge-fused"), dict(mqa_pair=True),
                    dict(pp_static="graph")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.validate(args(dsa_prep_overlap=True, **bad), 8, 4)
        for tp, pp in ((16, 2), (8, 1), (8, 2)):
            with self.assertRaises(ValueError):
                policy.validate(args(dsa_prep_overlap=True), tp, pp)

    def test_independent_ablations(self):
        with self.assertRaises(ValueError):
            policy.validate(args(dsa_prep_overlap=True, kda_state_cache="stream-store"), 8, 4)

    def test_disable_inherited_flags(self):
        env = {"KIMI_SM80_KDA_STATE_CACHE": "stream-rw",
               "KIMI_SM80_DSA_PREP_OVERLAP": "1"}
        policy.apply_env(args(), env)
        self.assertEqual(env["KIMI_SM80_KDA_STATE_CACHE"], "stock")
        self.assertEqual(env["KIMI_SM80_DSA_PREP_OVERLAP"], "0")


if __name__ == "__main__":
    unittest.main()
