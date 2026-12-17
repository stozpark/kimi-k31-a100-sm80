import json
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
launch = NS(**runpy.run_path(str(ROOT/"scripts/launch.py")))
route = NS(**runpy.run_path(str(ROOT/"overlay/vllm/v1/attention/ops/sm80_mm_route.py")))


class MockScheduler:
    def _update_request_with_output(self, request, tokens, stale):
        return tokens, False

    def update_draft_token_ids(self, batch):
        self.requests["r"].spec_token_ids = [1,2,3,4]


class Phase6(unittest.TestCase):
    def test_budget(self):
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler":NS(Scheduler=MockScheduler)}):
            cls = runpy.run_path(str(ROOT/"overlay/vllm/v1/core/sched/sm80_budget.py"))["SM80BudgetScheduler"]
        s = cls()
        r = NS(sampling_params=NS(temperature=0), is_finished=lambda:False, is_prefill_chunk=False)
        s.requests = {"r":r}
        s._verified_request = r
        for n, temp, expected in [(1,0,4),(1,0,4),(1,0,2),(1,1,4),(3,0,4)]:
            r.sampling_params.temperature = temp
            s._update_request_with_output(r,[7]*n)
            s.update_draft_token_ids(NS(req_ids=["r"]))
            self.assertEqual(r.spec_token_ids,list(range(1,expected+1)))

    def test_prefix(self):
        r = route.TextRoute()
        for seen in (0, 640, 1280, 0):
            req = NS(req_id="r", mm_features=[NS(modality="image")],
                     num_computed_tokens=seen, prompt_token_ids=[5])
            step = NS(scheduled_new_reqs=[req],num_scheduled_tokens={"r":8},finished_req_ids=set())
            self.assertEqual(r.select(step, True),seen==0)
            step.scheduled_new_reqs=[]
            self.assertEqual(r.select(step, True),seen==0)

    def test_matrix(self):
        for rank in range(4):
            for mode in ("rows-guarded","context-merge-balanced-offset"):
                for warps in (1,2,4):
                    for adaptive in (False,True):
                        opts = f"""--rank {rank} --layout 4n-tp8-pp4 --head localhost --model dummy
                        --seqs 1 --spec 4 --draft dummy --experimental-spec-pp --prefix
                        --image-fast-prefill --prefill-shard guarded-rows --prefill-key-reuse
                        --tp-indexer-shard {mode} --decode-direct-select --marlin-situ-qdq
                        --marlin-route-align --small-m-warps {warps} """
                        opts += ("--adaptive-spec --graph eager --draft-mode greedy-standard"
                                 if adaptive else "--graph decode --fused-markov")
                        cmd = launch.command(launch.parser().parse_args(opts.split()))
                        self.assertIn("--enable-prefix-caching",cmd)
                        self.assertEqual("--no-async-scheduling" in cmd,adaptive)
                        self.assertNotIn("--language-model-only",cmd)
                        self.assertEqual(json.loads(cmd[cmd.index("--speculative-config")+1])["num_speculative_tokens"],4)
