import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from c1_evidence import bench_trial, compare_trials, load_trials, match_profiles, observed_lengths


def trial(inp=75481, scale=1.):
    return dict(completed=8, failed=0, input_lens=[inp]*8, output_lens=[128]*8,
                total_input_tokens=8*inp, total_output_tokens=1024,
                ttfts=[14.2*scale]*8, latencies=[(14.2+127*.03)*scale]*8,
                errors=[""]*8)


def step(i=1, offset=0, indexer_count=24):
    return dict(step=i, shape=[4096, 4096*(i-1), 4096*i, 0], layout=[24,23,23,23],
                kinds=["KDA","DSA"], components=dict(kda_attention=10., dsa_attention=20.+offset, moe=30.),
                indexer=dict(expected_dsa_layers=24, observed_dsa_layers=indexer_count, observed_sum_ms=5.+offset),
                stage_span_ms=[20.,20.,20.,20.])


class Evidence(unittest.TestCase):
    def test_real_length_regression(self):
        a,b = bench_trial(trial(),128), bench_trial(trial(scale=69.6/14.2),128)
        report = compare_trials([a]*3,[b]*3)
        self.assertEqual(report["observed_input_tokens_min"],75481)
        self.assertAlmostEqual(report["median_paired_ratios"]["median_ttft_ms"],69.6/14.2)
        self.assertAlmostEqual(a["median_tpot_ms"],30.)
        self.assertEqual(report["status"],"DIAGNOSTIC_ONLY")
        with self.assertRaises(ValueError):
            compare_trials([a],[bench_trial(trial(inp=75482),128)])

    def test_prefill_only(self):
        a = trial()
        a.update(output_lens=[1]*8, total_output_tokens=8, latencies=a["ttfts"][:])
        t=bench_trial(a,1)
        r=compare_trials([t],[t])
        self.assertEqual(set(r["median_paired_ratios"]),{"median_ttft_ms","p95_ttft_ms"})
        self.assertNotIn("median_tpot_ms",t)

    def test_profile_bench_summary_and_rejection(self):
        import profile_bench
        for vary in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)
                for i in range(3):
                    (d/f"stock-i131072-c1-r{i}.json").write_text(json.dumps(trial(75481+i if vary else 75481)))
                before=dict(num_drafts=0,num_draft_tokens=0,num_accepted_tokens=0)
                after=dict(num_drafts=100,num_draft_tokens=400,num_accepted_tokens=35)
                args=["profile_bench.py","--model","/model","--label","stock","--out",tmp,
                      "--context","131072","--output","128","--spec"]
                with patch.object(sys,"argv",args),patch.object(profile_bench,"counters",side_effect=[before,after]), \
                        patch.object(profile_bench.subprocess,"run") as run,contextlib.redirect_stdout(io.StringIO()):
                    profile_bench.main()
                    run.assert_called_once()
                doc=json.loads((d/"stock-summary.json").read_text())
                self.assertEqual(doc["requested_input_tokens"],131072)
                self.assertEqual(doc["observed_input_tokens_min"],75481)
                self.assertEqual(doc["input_tokens"],None if vary else 75481)
                self.assertAlmostEqual(doc["median_decode_tps"],1000/30)
                self.assertEqual(doc["acceptance_length"],1.35)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);bad=trial();bad["output_lens"]=[127,129]+[128]*6
            (d/"bad-i131072-c1-r0.json").write_text(json.dumps(bad))
            args=["profile_bench.py","--model","/model","--label","bad","--out",tmp,
                  "--context","131072","--output","128","--repeats","1"]
            with patch.object(sys,"argv",args),patch.object(profile_bench,"counters",return_value={}), \
                    patch.object(profile_bench.subprocess,"run"),self.assertRaises(ValueError):
                profile_bench.main()
            self.assertFalse((d/"bad-summary.json").exists())

    def test_missing_invalid_and_pooled_output(self):
        for key,value in (("failed",1),("completed",7),("input_lens",None),
                          ("output_lens",[127,129]+[128]*6),("total_input_tokens",1),
                          ("total_output_tokens",1023),("ttfts",[float("nan")]*8),
                          ("latencies",[1.]*8),("errors",["err"]+[""]*7)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                d=trial();d[key]=value;bench_trial(d,128)

    def test_repeat_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for i,n in enumerate((75481,75482,75483)):
                (p/f"stock-i131072-c1-r{i}.json").write_text(json.dumps(trial(n)))
            s=observed_lengths(load_trials(p,"stock",131072,128,3))
            self.assertEqual(s["observed_input_tokens_min"],75481)
            self.assertEqual(s["observed_input_tokens_max"],75483)
            with self.assertRaises(FileNotFoundError): load_trials(p,"stock",131072,128,4)
            with self.assertRaises(ValueError): load_trials(p,"../stock",131072,128,3)

    def test_profile_pairs_and_nested_coverage(self):
        a=[step(1),step(2)]
        b=[step(1,50),step(2,60,23)]
        b[0]["step"]=3;b[1]["step"]=4
        s=match_profiles(a,b)
        self.assertEqual(s["sampled_layer_sum_delta_ms"],110.)
        self.assertEqual(s["components_ranked_by_added_ms"][0],"dsa_attention")
        self.assertEqual(s["samples"][0]["nested_indexer_delta_ms"],50.)
        self.assertIsNone(s["samples"][1]["nested_indexer_delta_ms"])
        self.assertEqual(s["sampled_component_delta_ms"]["moe"],0.)

    def test_reject_mismatched_profiles(self):
        a=[step(1),step(2)]
        for field,value in (("shape",[1,0,1,0]),("layout",[31,31,31]),("kinds",["DSA"]),("components",{"moe":1.})):
            with self.subTest(field=field),self.assertRaises(ValueError):
                b=copy.deepcopy(a);b[1][field]=value;match_profiles(a,b)
        with self.assertRaises(ValueError): match_profiles(a,a[:-1])


if __name__ == "__main__":
    unittest.main()
