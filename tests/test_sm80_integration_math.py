"""Host checks: exact standard rejection, launch policy, alignment addresses."""
import ast
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import runpy
import unittest
import random

ROOT = Path(__file__).resolve().parents[1]
launch = runpy.run_path(str(ROOT/"scripts/launch.py"))


class Integration(unittest.TestCase):
    def test_adaptive(self):
        base = "--layout 4n-tp8-pp4 --head localhost --model x --rank 0 --seqs 1 --spec 4 --draft d --experimental-spec-pp --adaptive-spec --graph decode --draft-mode "
        for mode in ("greedy-standard","probabilistic-standard"):
            args = launch["parser"]().parse_args((base+mode).split())
            with self.assertWarnsRegex(RuntimeWarning, "fixed spec4"):
                cmd = launch["command"](args)
            self.assertIn("--no-async-scheduling",cmd)
            self.assertIn("FULL_DECODE_ONLY",str(cmd))
            self.assertNotIn("--scheduler-cls", cmd)
        with self.assertRaises(ValueError):
            launch["command"](launch["parser"]().parse_args((base+"probabilistic-block").split()))

    def test_standard_rejection(self):
        # Marginalize one draft at each history, including zero support.
        grid = [F(i,4) for i in range(5)]
        for width in (2,4):
            for a,b in product(grid,repeat=2):
                paths = {(): (F(1), F(1))}
                for depth in range(width):
                    nxt = {}
                    for prefix,(mass,expected) in paths.items():
                        p = a if sum(prefix)%2 else 1-a
                        q = b if depth%2 else 1-b
                        both = [min(p,q),min(1-p,1-q)]
                        residual = [max(p-q,0),max(q-p,0)]
                        reject = 1-sum(both)
                        for x in (0,1):
                            recovery = residual[x]/sum(residual) if reject else 0
                            actual = mass*(both[x]+reject*recovery)
                            target = expected*(p if x==0 else 1-p)
                            self.assertEqual(actual,target)
                            nxt[prefix+(x,)] = actual,target
                    paths = nxt

    def test_tile_and_padding(self):
        src = ROOT/"overlay/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py"
        fn = next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="_sm80_tile")
        ns = {}
        exec(compile(ast.Module([fn],type_ignores=[]),"tile","exec"),ns)
        for k,n in product((64,96,128,256,7168),repeat=2):
            for tk,tn in ((64,128),(128,64),(128,128)):
                result=ns["_sm80_tile"](f"{tk}x{tn}",k,n)
                self.assertEqual(bool(result),k%tk==0 and n%tn==0)
                if result:
                    self.assertEqual(result,dict(thread_k=tk,thread_n=tn,blocks_per_sm=1))
        rng=random.Random(123)
        for c in range(1,129):
            for e in (1,3,896):
                ids=[rng.randrange(e) for _ in range(c)]
                r=1<<(c-1).bit_length()
                keys=sorted(v*r+i for i,v in enumerate(ids))
                padded=[c]*(8*c)
                pad=0
                for i,key in enumerate(keys):
                    if not i or key//r!=keys[i-1]//r:
                        start=i
                    padded[i+pad]=key%r
                    if i+1==c or key//r!=keys[i+1]//r:
                        pad+=(-(i-start+1))%8
                ref=[]
                for v in sorted(set(ids)):
                    ref.extend(j for j,w in enumerate(ids) if w==v)
                    ref.extend([c]*((-len(ref))%8))
                self.assertEqual(padded[:c+pad],ref)

    def test_paged_transaction(self):
        import torch
        import sys
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from vllm.v1.attention.ops import sm80_prefill_paged as paged
        rows = 16
        q = torch.zeros(rows,32,128,dtype=torch.float8_e4m3fn)
        cache = torch.zeros(64,64,132,dtype=torch.uint8)
        w = torch.zeros(rows,32)
        table = torch.arange(64,dtype=torch.int32)[None,:]
        cu = torch.tensor([0,4096],dtype=torch.int32)
        ks = torch.zeros(rows,dtype=torch.int32)
        ke = torch.arange(4081,4097,dtype=torch.int32)
        from itertools import product
        from unittest.mock import Mock
        for mode, (repair, fail) in product(("shadow","guarded"),
                                             [(False,False),(True,False),(True,True)]):
            logger = Mock()
            calls = []
            out = torch.full((rows,2048),-77,dtype=torch.int32)
            def window(route, query, kv, weight, starts, ends, width, target, *args, **kw):
                self.assertEqual(route,mode+"-rows")
                kw["paged_owner"](query,weight,ends)
                if repair:
                    kw["ensure_kv"]()
                target.fill_(42)
                return not fail or ends[-1].item()!=4096
            modules = {
                "vllm.distributed":NS(get_tp_group=lambda:NS(rank_in_group=0)),
                "vllm.model_executor.layers.indexer_topk":NS(get_indexer_topk=None),
                "vllm.v1.attention.ops.mqa_logits_triton":NS(fp8_mqa_logits_triton=None),
                "vllm.v1.attention.ops.sm80_prefill_shard":NS(certify=None,run_window=window),
                "vllm.v1.attention.ops.sm80_indexer_audit":NS(row_selection=None,same_bits=None),
                "vllm.logger":NS(init_logger=lambda _:logger)}
            with patch.dict(sys.modules,modules), patch.object(torch.cuda,"is_current_stream_capturing",return_value=False), patch.object(paged,"paged_scores") as score:
                ok = paged.run_chunk(mode,q,cache,w,table,cu,ks,ke,4096,4096,8,out,
                                     "auto",lambda:calls.append(1),row_scratch=(None,None),
                                     owner_trial=mode=="guarded")
                self.assertEqual(logger.info_once.called,mode=="guarded" and not fail)
                self.assertEqual(ok,not fail)
                self.assertEqual(len(calls),int(repair))
                self.assertEqual(score.call_count,2)
                self.assertTrue(score.call_args.kwargs["paired"])
                self.assertTrue(out.eq(-77 if fail else 42).all())

    def test_probabilistic_scheduler(self):
        import sys
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        class Base:
            def update_draft_token_ids(self,batch):
                self.requests["x"].spec_token_ids = batch.tokens
            def _update_request_with_output(self,r,ids,stale):
                return ids,False
        with patch.dict(sys.modules,{"vllm.v1.core.sched.scheduler":NS(Scheduler=Base)}):
            cls = runpy.run_path(str(ROOT/"overlay/vllm/v1/core/sched/sm80_budget.py"))["ProbabilisticBudgetScheduler"]
        s=cls()
        req=NS(is_prefill_chunk=False,is_finished=lambda:False,sampling_params=NS(temperature=0.7))
        s.requests={"x":req}
        s._verified_request=req
        for _ in range(3):
            s._update_request_with_output(req,[9])
        for proposal in product(range(3),repeat=4):
            s.update_draft_token_ids(NS(req_ids=["x"],tokens=list(proposal)))
            self.assertEqual(req.spec_token_ids,list(proposal[:2]))
        s._update_request_with_output(req,[1,2,3])
        s.update_draft_token_ids(NS(req_ids=["x"],tokens=[0,1,2,3]))
        self.assertEqual(len(req.spec_token_ids),4)
