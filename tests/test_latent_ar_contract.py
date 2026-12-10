"""CPU launch-policy and numerical-boundary contracts; not GPU execution."""
import pathlib
import struct
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import latent_ar_policy as policy


def args(**changes):
    base = dict(latent_ar_norm=True, tp_ar="custom", ar_algo="1stage",
                seqs=1, text_only=True, spec=4, graph="decode", ep=False,
                pp_static="off", tp_indexer_shard="off", dsa_prep_overlap=False,
                kda_state_cache="stock", marlin_fused_prep=False,
                marlin_route_align=False, fusion_plan=None, fused_moe=False,
                moe_mma=False, qdq_input_config="stock",
                qdq_epilogue_config="stock", qdq_round="stock")
    return SimpleNamespace(**(base | changes))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def reduce_rank_order(values):
    result = values[0]
    for value in values[1:]:
        result = f32(result + value)
    return bf16(result)


class Contract(unittest.TestCase):
    def test_default_off_preserves_startup(self):
        a = args(latent_ar_norm=False, tp_ar="auto", ar_algo="auto")
        policy.validate(a, 16, 2)
        env = {"KIMI_SM80_LATENT_AR_NORM": "1", "VLLM_ENABLE_STARTUP_PLAN": "1"}
        policy.apply_env(a, env)
        self.assertEqual(env, {"KIMI_SM80_LATENT_AR_NORM": "0",
                               "VLLM_ENABLE_STARTUP_PLAN": "1"})

    def test_explicit_one_stage_only(self):
        for pp in (3, 4):
            policy.validate(args(), 8, pp)
        for tp, pp in ((16, 2), (8, 1), (8, 2)):
            with self.assertRaises(ValueError):
                policy.validate(args(), tp, pp)
        for options in (dict(tp_ar="auto"), dict(tp_ar="nccl"),
                        dict(ar_algo="auto"), dict(ar_algo="2stage")):
            with self.assertRaises(ValueError):
                policy.validate(args(**options), 8, 4)

    def test_other_experiments_rejected(self):
        for options in (dict(seqs=2), dict(text_only=False), dict(spec=0),
                        dict(graph="eager"), dict(ep=True), dict(pp_static="graph"),
                        dict(tp_indexer_shard="context-merge-fused"),
                        dict(dsa_prep_overlap=True), dict(kda_state_cache="stream-rw"),
                        dict(marlin_fused_prep=True), dict(marlin_route_align=True),
                        dict(fusion_plan="old.json"), dict(fused_moe=True),
                        dict(moe_mma=True), dict(qdq_input_config="1,128,1"),
                        dict(qdq_epilogue_config="128,1"), dict(qdq_round="both")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                policy.validate(args(**options), 8, 4)

    def test_reprofile(self):
        env = {}
        policy.apply_env(args(), env)
        self.assertEqual(env, {"KIMI_SM80_LATENT_AR_NORM": "1",
                               "VLLM_ENABLE_STARTUP_PLAN": "0",
                               "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"})

    def test_native_rounding_counterexample(self):
        z, w = 1.00390625, 1.5
        self.assertEqual(bf16(bf16(z) * w), 1.5)
        self.assertEqual(bf16(z * w), 1.5078125)

    def test_rank_order_counterexample(self):
        values = [2.0**25, 1.0, -(2.0**25), 0.0, 0.0, 0.0, 0.0, 0.0]
        self.assertTrue(all(bf16(x) == x for x in values))
        self.assertEqual(reduce_rank_order(values), 0.0)
        self.assertEqual(reduce_rank_order([values[i] for i in (0,2,1,3,4,5,6,7)]), 1.0)


if __name__ == "__main__":
    unittest.main()
