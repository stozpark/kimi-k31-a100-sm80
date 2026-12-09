import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import launch
import profile_bench
import rank
import select_dual_fusion
import target_profiles
import verify_runtime


class Tests(unittest.TestCase):
    def args(self, layout="3n-tp8-pp3", extra=()):
        return launch.parser().parse_args([
            "--layout", layout, "--rank", "0", "--head", "10.1.0.1",
            "--model", "/models/kimi", *extra
        ])

    def test_base(self):
        c=launch.command(self.args())
        self.assertEqual(c[c.index("--pipeline-parallel-size")+1],"3")
        self.assertIn("--enforce-eager",c)
        self.assertEqual(c[c.index("--kv-cache-dtype")+1],"bfloat16")
        self.assertEqual(c[c.index("--attention-backend")+1],"TRITON_MLA_SPARSE")
        self.assertEqual(c[c.index("--moe-backend")+1],"marlin")

    def test_decode_backend_contract(self):
        # Pinned upstream specialized_decode_config accepts auto or
        # latency_specialized, and auto explicitly returns None (stock).
        # Test every named launch profile and rank of the supported layouts.
        for layout in ("3n-tp8-pp3", "4n-tp8-pp4", "4n-tp16-pp2"):
            nodes, _, _ = launch.LAYOUTS[layout]
            for name in target_profiles.PROFILES:
                if name=="spec4-local-greedy" and launch.LAYOUTS[layout][1]!=8:
                    continue
                for rank_id in range(nodes):
                    with self.subTest(layout=layout, profile=name, rank=rank_id):
                        a=self.args(layout, ["--draft", "/draft",
                            *target_profiles.profile_args(name,1)])
                        a.rank=rank_id
                        cmd=launch.command(a)
                        extra=json.loads(cmd[cmd.index("--additional-config")+1])
                        self.assertEqual(extra["decode_backend"],"auto")
                        self.assertEqual(extra["kda_decode_backend"],
                                         "native" if a.native_kda else "triton")

    def test_worker(self):
        a=self.args(); a.rank=2
        self.assertIn("--headless",launch.command(a))

    def test_4nodes(self):
        c=launch.command(self.args("4n-tp16-pp2"))
        self.assertEqual(c[c.index("--tensor-parallel-size")+1],"16")

    def test_spec_guard(self):
        with self.assertRaises(ValueError):
            launch.command(self.args(extra=["--spec","7","--draft","/draft"]))

    def test_spec_pass(self):
        c=launch.command(self.args("4n-tp16-pp2",[
            "--spec","5","--draft","/draft","--experimental-spec-pp"]))
        self.assertEqual(json.loads(c[c.index("--speculative-config")+1])["num_speculative_tokens"],5)

    def test_tp_guard(self):
        with self.assertRaises(ValueError):
            launch.command(self.args("3n-tp24-pp1"))

    def test_native_spec_exclusion(self):
        with self.assertRaises(ValueError):
            launch.command(self.args(extra=["--native-kda","--spec","4","--draft","/draft","--experimental-spec-pp"]))

    def test_draft_w8a16_profile(self):
        c=launch.command(self.args("4n-tp16-pp2",[
            "--draft","/draft",*target_profiles.profile_args("spec4-fused-w8a16",1)]))
        spec=json.loads(c[c.index("--speculative-config")+1])
        self.assertEqual(spec["draft_lm_head_quantization"],"fp8")
        self.assertEqual(spec["draft_tensor_parallel_size"],16)
        self.assertEqual(spec["num_speculative_tokens"],4)

    def test_dual_fusion_profiles(self):
        a=self.args("4n-tp16-pp2",["--draft","/draft",*target_profiles.profile_args("spec4-dual-fusion",1)])
        self.assertTrue(a.fused_moe and a.fused_kda_verify)
        spec=json.loads(launch.command(a)[launch.command(a).index("--speculative-config")+1])
        self.assertEqual(spec["num_speculative_tokens"],4)
        self.assertEqual((a.moe_tile_n,a.moe_tile_k,a.moe_route_group,a.kda_v_tile),(32,64,2,8))
        with self.assertRaises(ValueError):
            launch.command(self.args(extra=["--fused-kda-verify"]))
        with self.assertRaises(ValueError):
            launch.command(self.args(extra=["--fused-moe","--moe","auto"]))

    def test_mma_moe_profiles(self):
        for layout in ("3n-tp8-pp3","4n-tp8-pp4","4n-tp16-pp2"):
            for name, width in (("spec4-mma-moe",4),("spec7-mma-moe",7)):
                with self.subTest(layout=layout,name=name):
                    a=self.args(layout,["--draft","/draft","--text-only",
                        "--pp-static","graph","--pp-fused-pack","--pp-pack-sampled",
                        *target_profiles.profile_args(name,1)])
                    self.assertTrue(a.moe_mma and a.fused_kda_verify)
                    self.assertFalse(a.fused_moe)
                    self.assertEqual(a.spec,width)
                    self.assertIn("--speculative-config",launch.command(a))
                    self.assertEqual((a.mma_n,a.mma_k,a.mma_split_w13,
                                      a.mma_split_w2,a.mma_warps),(32,64,2,2,4))
        for extra in (["--moe-mma","--fused-moe"],
                      ["--moe-mma","--moe","auto"]):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=extra))
        with self.assertRaises(ValueError):
            launch.command(self.args("4n-tp32-pp1",[
                "--experimental-tp","--moe-mma"]))
        self.assertFalse(self.args().moe_mma)

    def test_fusion_selection_rejects_incomplete_or_regressed_cases(self):
        choose=select_dual_fusion.choose
        records=[{"case":1,"config":[32,64,2],"speedup":1.3},
                 {"case":5,"config":[32,64,2],"speedup":1.1},
                 {"case":1,"config":[64,64,2],"speedup":2.0},
                 {"case":1,"config":[16,32,1],"speedup":1.5},
                 {"case":5,"config":[16,32,1],"speedup":0.99}]
        winner=choose(records,{1,5},lambda r:r["case"],lambda r:tuple(r["config"]),1.05)
        self.assertEqual(winner["config"],(32,64,2))
        self.assertIsNone(choose(records,{1,5,8},lambda r:r["case"],lambda r:tuple(r["config"]),1.05))

    def test_static_pp_opt_in(self):
        for layout in ("3n-tp8-pp3", "4n-tp8-pp4", "4n-tp16-pp2"):
            for mode in ("direct", "packed", "graph"):
                with self.subTest(layout=layout, mode=mode):
                    a = self.args(layout, [
                        "--draft", "/draft", "--text-only",
                        "--pp-static", mode, "--pp-pack-sampled",
                        *(["--pp-fused-pack"] if mode != "direct" else []),
                        *target_profiles.profile_args("spec4-dual-fusion", 1),
                    ])
                    self.assertEqual(a.pp_static, mode)
                    self.assertEqual(a.pp_fused_pack, mode != "direct")
                    self.assertEqual(a.pp_static_rows, 8)
                    self.assertIn("--compilation-config", launch.command(a))
                    self.assertIn("--speculative-config", launch.command(a))
        self.assertEqual(self.args().pp_static, "off")

    def test_static_pp_rejects_incompatible_config(self):
        for extra in (
            ["--pp-static", "direct", "--text-only"],  # default C4
            ["--pp-static", "direct", "--seqs", "1"],  # not text-only
            ["--pp-pack-sampled"],  # static not enabled
            ["--pp-fused-pack"],
            ["--pp-static", "direct", "--seqs", "1", "--text-only",
             "--pp-fused-pack"],
            ["--pp-static", "packed", "--seqs", "1", "--text-only",
             "--pp-static-rows", "8", "--batch-tokens", "4"],
            ["--pp-static", "direct", "--seqs", "1", "--text-only",
             "--spec", "4", "--draft", "/draft", "--experimental-spec-pp",
             "--pp-static-rows", "4"],
            ["--pp-static", "direct", "--seqs", "1", "--text-only",
             "--spec", "4", "--draft", "/draft", "--experimental-spec-pp",
             "--draft-tp", "1"],
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                launch.command(self.args(extra=extra))
        with self.assertRaises(ValueError):
            launch.command(self.args("3n-tp24-pp1", [
                "--experimental-tp", "--text-only", "--seqs", "1",
                "--pp-static", "direct",
            ]))

    def test_c1_30_profiles(self):
        for width in range(1,8):
            a=self.args(extra=["--draft","/draft","--spec",str(width),"--experimental-spec-pp"])
            cmd=launch.command(a)
            spec=json.loads(cmd[cmd.index("--speculative-config")+1])
            self.assertEqual(spec["num_speculative_tokens"],width)
        a=self.args(extra=["--draft","/draft",*target_profiles.profile_args("spec4-local-greedy",1)])
        cmd=launch.command(a)
        spec=json.loads(cmd[cmd.index("--speculative-config")+1])
        self.assertEqual((spec["draft_sample_method"],spec["rejection_sample_method"]),("greedy","standard"))
        self.assertFalse(a.fused_markov)
        self.assertIn("--disable-custom-all-reduce",launch.command(self.args(extra=["--tp-ar","nccl"])))
        for bad in (
            ["--draft-local-greedy"],
            ["--tp-ar","nccl","--ar-threads","128"],
            ["--draft","/draft","--spec","4","--experimental-spec-pp","--draft-head","fp8","--draft-tp","1"],
        ):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=bad))
        with self.assertRaises(ValueError):
            launch.command(self.args("4n-tp16-pp2",["--tp-ar","custom"]))

    def test_marlin_qdq_matched_profiles(self):
        self.assertEqual(target_profiles.DEFAULT, "spec4-marlin-qdq")
        for width in range(1,8):
            a=self.args(extra=["--draft","/draft",
                *target_profiles.profile_args(f"spec{width}-marlin-qdq",1)])
            launch.command(a)
            self.assertEqual(a.spec,width)
            self.assertTrue(a.marlin_situ_qdq and a.fused_markov and a.pack_dsa)
            self.assertFalse(a.fused_moe or a.moe_mma or a.fused_kda_verify)
        args=["--draft","/draft","--text-only",
              *target_profiles.profile_args("spec4-marlin-qdq",1)]
        a=self.args(extra=[*args,"--pp-static","direct","--pp-static-rows","5",
                           "--qdq-input-config","1,128,1","--qdq-epilogue-config","128,1",
                           "--qdq-round","both","--marlin-route-align","--markov-block","1024"])
        launch.command(a)
        self.assertEqual((a.qdq_input_config,a.qdq_epilogue_config,a.qdq_round),
                         ("1,128,1","128,1","both"))
        self.assertTrue(a.marlin_route_align)
        self.assertEqual(a.markov_block,1024)
        for extra in (["--qdq-round","both"],["--marlin-route-align"],
                      ["--markov-block","512"]):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=extra))
        for bad in (["--fused-moe"],["--moe-mma"],["--seqs","2"],["--ep"]):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=[*args,"--marlin-route-align",*bad]))

    def test_quality_core_candidate_guards(self):
        common=["--draft","/draft","--text-only",
                *target_profiles.profile_args("spec4-marlin-qdq",1)]
        for flags in (["--native-marlin-epilogue"],
                      ["--latent-ar-norm","--tp-ar","custom"],
                      ["--draft-mode","probabilistic-standard",
                       "--history-prefix-costs","30,31,32,33"]):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=[*common,*flags]))
            launch.command(self.args(extra=[*common,"--quality-experiment",*flags]))
        for flags in (["--latent-ar-norm"],["--history-prefix-costs","30,31,32,33"],
                      ["--native-marlin-epilogue","--latent-ar-norm","--tp-ar","custom"],
                      ["--native-marlin-epilogue","--pp-static","direct"],
                      ["--native-marlin-epilogue","--qdq-round","both"]):
            with self.assertRaises(ValueError):
                launch.command(self.args(extra=[*common,"--quality-experiment",*flags]))

    def test_invalid_pp_partition(self):
        with self.assertRaises(ValueError):
            launch.command(self.args(extra=["--pp-layers","30,30,30"]))

    def test_tuning_defaults(self):
        a=self.args()
        self.assertEqual((a.mqa_ctas_per_sm,a.mla_splits),(8,0))
        self.assertFalse(a.mla_vector_reduce)

    def test_rank(self):
        with tempfile.TemporaryDirectory() as d:
            for label,tpot in [("slow",50),("fast",20),("bad",1)]:
                for i in range(3):
                    v={"median_tpot_ms":tpot,"p95_tpot_ms":2*tpot,"median_ttft_ms":100,
                       "completed":8,"total_output":4096,"failed":int(label=="bad")}
                    pathlib.Path(d,f"{label}-i4096-c1-r{i}.json").write_text(json.dumps(v))
            self.assertEqual([r["label"] for r in rank.rank(d,4096,512,3)],["fast","slow"])

    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(rank.rank(d,4096,512,3),[])

    def test_counter_deltas(self):
        b={"num_drafts":10,"num_draft_tokens":40,"num_accepted_tokens":20}
        a={"num_drafts":20,"num_draft_tokens":80,"num_accepted_tokens":50}
        r=profile_bench.difference(b,a)
        self.assertEqual(r["acceptance_length"],4)
        self.assertEqual(r["acceptance_rate"],.75)
        with self.assertRaises(RuntimeError):
            profile_bench.difference(a,b)
        missing=profile_bench.difference({"num_drafts":10},{"num_drafts":20})
        self.assertIsNone(missing["acceptance_length"])
        self.assertIn("num_accepted_tokens",missing["missing_spec_counters"])
        with self.assertRaises(RuntimeError):
            profile_bench.difference({"num_drafts":0,"num_draft_tokens":0,"num_accepted_tokens":0},
                                     {"num_drafts":1,"num_draft_tokens":1,"num_accepted_tokens":2})

    def test_overlay_manifest(self):
        manifest=json.loads((ROOT/"overlay"/"manifest.json").read_text())
        seen=set()
        for e in manifest["files"]:
            self.assertNotIn(e["path"],seen)
            seen.add(e["path"])
            self.assertTrue((ROOT/"overlay"/e["path"]).is_file())
            if e["base_blob"] is not None:
                self.assertRegex(e["base_blob"],r"^[0-9a-f]{40}$")
        actual={str(p.relative_to(ROOT/"overlay")) for p in (ROOT/"overlay").rglob("*") if p.is_file() and p.name!="manifest.json" and "__pycache__" not in p.parts and p.suffix!=".pyc"}
        self.assertEqual(seen,actual)

if __name__=="__main__":
    unittest.main()
