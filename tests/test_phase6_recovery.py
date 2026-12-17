import copy
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"scripts")]+sys.path):
    prefix = NS(**runpy.run_path(str(ROOT/"scripts/check_image_prefix.py")))
launch = NS(**runpy.run_path(str(ROOT/"scripts/launch.py")))


class Base:
    def update_from_output(self, step, result):
        return self._update_request_with_output(self.requests["r"],result.ids,result.stale)

    def _update_request_with_output(self,req,ids,stale):
        return ids, False

    def schedule(self, throttle_prefills=False):
        return list(self.running[0].spec_token_ids), throttle_prefills

    def _update_after_schedule(self, step):
        self.advanced = True


with patch.dict(sys.modules,{"vllm.v1.core.sched.scheduler": NS(Scheduler=Base)}):
    Scheduler = runpy.run_path(str(ROOT/"overlay/vllm/v1/core/sched/sm80_budget.py"))["SM80BudgetScheduler"]


class Recovery(unittest.TestCase):
    def test_pending_and_slots(self):
        s = Scheduler()
        s.num_sampled_tokens_per_step = 1
        for k in (2,4):
            for pending in (0,1,2):
                for inflight in (0,1):
                    for placeholders in (0,1):
                        r = NS(num_tokens=20,num_computed_tokens=20-pending,
                               num_in_flight_tokens=inflight,num_output_placeholders=placeholders,
                               spec_token_ids=list(range(k)))
                        s.running = [r]
                        ids, throttle = s.schedule(True)
                        self.assertTrue(throttle)
                        self.assertEqual(len(ids),k if pending==1 and not inflight and not placeholders else 0)
            for n in range(1,7):
                ids = list(range(k))
                step = NS(num_scheduled_tokens={"r":n},scheduled_spec_decode_tokens={"r":ids})
                s.advanced = False
                if n <= k:
                    with self.assertRaisesRegex(RuntimeError,"invalid verification"):
                        s._update_after_schedule(step)
                    self.assertFalse(s.advanced)
                else:
                    s._update_after_schedule(step)
                    ids.clear()
                    self.assertEqual(step.scheduled_spec_decode_tokens["r"],list(range(k)))

    def test_completed_verifications_only(self):
        s = Scheduler()
        s.requests = {"r":NS(),"other":NS()}
        def finish(drafts, n=1, stale=False):
            s.update_from_output(NS(scheduled_spec_decode_tokens=drafts),
                                 NS(ids=[7]*n, stale=stale))
            self.assertIsNone(s._verified_request)
        for d in ({}, {"r":[]}, {"r":[-1]*4}, {"other":[5,6]}):
            finish(d)
        s.update_from_output(NS(scheduled_spec_decode_tokens={"r":[1,2]}),
            NS(ids=[7],stale=False,req_ids=["r"],num_verified_tokens_per_req=[0]))
        finish({"r":[1,2,3,4]},stale=True)
        self.assertEqual(s._misses,0)
        for _ in range(2):
            finish({"r":[1,2,3,4]})
        self.assertEqual(s._budget,4)
        finish({})
        finish({"r":[1,2,3,4]})
        self.assertEqual(s._budget,2)
        finish({"r":[1,2]},n=3)
        self.assertEqual(s._budget,4)

    def test_trial(self):
        for graph in ("eager","decode"):
            flags = f"--layout 4n-tp8-pp4 --head localhost --rank 0 --seqs 1 --model x --spec 4 --draft y --experimental-spec-pp --graph {graph} --draft-mode greedy-standard --adaptive-trial"
            with self.assertRaises(ValueError):
                launch.command(launch.parser().parse_args(flags.split()))
            cmd = launch.command(launch.parser().parse_args(flags.split()+["--adaptive-spec"]))
            self.assertIn("--no-async-scheduling",cmd)
            self.assertTrue(cmd[cmd.index("--scheduler-cls")+1].endswith(".SM80BudgetScheduler"))

    def test_prefix(self):
        ref = [dict(answer=w,n=5300,ids=[i],cached=0,finish="stop")
               for i,(w,_) in enumerate(prefix.CASES)]
        prefix.check(ref)
        rows = copy.deepcopy(ref)
        for i in (1,3,4,6,7):
            rows[i]["cached"] = 5120
        prefix.check(rows,ref)
        for i,k,v in [(1,"cached",None),(2,"cached",5120),(3,"cached",0),
                      (4,"ids",[99]),(2,"answer","red"),(5,"n",5400)]:
            bad = copy.deepcopy(rows)
            bad[i][k] = v
            with self.assertRaises(ValueError):
                prefix.check(bad,ref)

    def test_image_scope_isolation(self):
        mod = NS(**runpy.run_path(str(ROOT/"overlay/vllm/v1/attention/ops/sm80_mm_route.py")))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with mod.route_scope(True, image=True):
                self.assertTrue(mod.image_prefill.get())
                with mod.route_scope(True):
                    self.assertFalse(mod.image_prefill.get())
                self.assertTrue(mod.image_prefill.get())
                raise RuntimeError("abort")
        self.assertFalse(mod.image_prefill.get())

    def test_preemption(self):
        route = runpy.run_path(str(ROOT/"overlay/vllm/v1/attention/ops/sm80_mm_route.py"))["TextRoute"]()
        route.text_id = "r"
        step = NS(preempted_req_ids={"r"},finished_req_ids=set(),scheduled_new_reqs=[],num_scheduled_tokens={"r":3})
        self.assertFalse(route.select(step, True))
