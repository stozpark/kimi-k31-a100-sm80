from pathlib import Path
import runpy
import json
import unittest

assess = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/check_sm80_replay.py"))["assess"]


class Gate(unittest.TestCase):
    def result(self, case, **updates):
        image = case=="image"
        counts = dict(ordered_equal=4096, order_only=0, tied_set_changed=0,unique_set_changed=0)
        ab = dict(counts, ordered_equal=4096-int(image),tied_set_changed=int(image))
        d = dict(kind="prefill", mode="shadow-rows", status="PASS", failed_checks={},
                 stock_returned=True, checks=[[True]*12]*8, key_reuse=True, reused_pairs=2048,
                 layer=f"model.layers.{7 if image else 3}.self_attn",rows=4096,width=4096,
                 image_window=image,paged_owner=not image,repair_score_bits=True,
                 repair_semantic_selection=True,selection_deltas_per_rank=[dict(stock_aa=counts,candidate_ab=ab)]*8,
                 cutoff_ties=int(image), rejected_rows=int(image),full_window_repair=image,
                 recomputed_rows=4096 if image else 0,repair_exact_set=not image)
        d.update(updates)
        return assess(["rank=0 SM80_INDEXER_AUDIT "+json.dumps(d)],case)

    def test_coverage(self):
        self.assertEqual(self.result("paged")["status"],"PASS_COMPONENT")
        self.assertEqual(self.result("image")["tied_rank_rows_ab"],8)
        for args in (dict(layer="model.layers.17.x"),dict(image_window=False),dict(checks=[])):
            self.assertEqual(self.result("image",**args)["status"],"INCONCLUSIVE")
        self.assertEqual(self.result("paged",paged_owner=False)["status"],"INCONCLUSIVE")
        self.assertEqual(assess(["SM80_INDEXER_AUDIT {"],"paged")["status"],"INCONCLUSIVE")

    def test_failures(self):
        for args in (dict(recomputed_rows=1),dict(repair_score_bits=False),
                     dict(failed_checks={"2":["owner"]}),dict(rejected_rows=0)):
            self.assertEqual(self.result("image",**args)["status"],"FAIL")
        self.assertEqual(assess(["FAIL_PREFILL"],"image")["status"],"FAIL")

    def test_mixed_and_multi_are_independent(self):
        fields=dict(paged_owner=False,chunk_requests=2,mixed_decode=False,width=5096)
        self.assertEqual(self.result("multi",**fields)["status"],"PASS_COMPONENT")
        self.assertEqual(self.result("mixed",**fields)["status"],"INCONCLUSIVE")
        fields.update(chunk_requests=1,mixed_decode=True)
        self.assertEqual(self.result("mixed",**fields)["status"],"PASS_COMPONENT")
        self.assertEqual(self.result("multi",**fields)["status"],"INCONCLUSIVE")
        self.assertEqual(self.result("mixed",layer="",**fields)["status"],"INCONCLUSIVE")
        self.assertEqual(self.result("mixed",repair_score_bits=False,**fields)["status"],"FAIL")

    def test_partial_image_repair(self):
        args=dict(image_window=True,paged_owner=False,chunk_requests=1,mixed_decode=False,
                  rejected_rows=1,recomputed_rows=1,tie_replay_scope="partial")
        self.assertEqual(self.result("selective",**args)["status"],"PASS_COMPONENT")
        self.assertEqual(self.result("selective",repair_score_bits=False,**args)["status"],"FAIL")
        self.assertEqual(self.result("selective",full_window_repair=True,**args)["status"],"FAIL")
        args["rejected_rows"]=0
        self.assertEqual(self.result("selective",**args)["status"],"INCONCLUSIVE")
