"""Replay pinned upstream CPU control flow, with synthetic DSpark logits and PP state."""
import argparse
import ast
import hashlib
import logging
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def source(root, name, sha):
    path = root/"vllm/v1"/name
    raw = path.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() != sha:
        raise ValueError(f"expected pinned upstream source: {path}")
    return raw.decode()


def block(src, begin, end):
    import textwrap
    lines = src.splitlines(True)
    return compile(textwrap.dedent("".join(lines[begin-1:end])), "pinned_upstream", "exec")


def function(src, name):
    tree = ast.parse(src)
    fn, = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name == name]
    env = {"torch":torch}
    exec("from __future__ import annotations\n"+ast.unparse(fn),env)
    return env[name]


def replay(root):
    sched = source(root,"core/sched/scheduler.py","dc2bb6f2d29dc292248a61c74286c6d93d6c2089")
    runner = source(root,"worker/gpu/model_runner.py","df03d082091420329c4d4613a4cad4db06633b82")
    ds = source(root,"worker/gpu/spec_decode/dspark/speculator.py","2aeafb2b60ffee92e73e572a6756e893cfe5c921")
    # Only extract the assignments before CUDA transfers and model calls.
    spec = next(n for n in ast.walk(ast.parse(sched)) if isinstance(n,ast.If)
                and ast.unparse(n.test)=="request.spec_token_ids" and "num_scheduled_spec_tokens =" in ast.unparse(n))
    select = block(sched,spec.lineno,spec.end_lineno)
    count = block(runner,1542,1549)
    advance = block(sched,1986,1987)
    drain = block(sched,2571,2571)
    rollback = block(sched,2617,2628)
    chain = function(ds,"_sample_markov_chain")
    model = NS(markov_bias=lambda prev: torch.nn.functional.one_hot((prev+1)%8,8).float())
    fake = NS(model=model,num_speculative_steps=4,use_confidence_head=False,
              _fuse_markov_bias=False,_markov_step=lambda prev,h,s:(prev,s),
              _sample_logits=lambda x,*args:x.argmax(dim=1))
    out = torch.empty((1,4),dtype=torch.long)
    chain(fake,torch.zeros(1,4,8),torch.zeros(4,1),torch.tensor([1]),out,out,out)
    assert out.tolist()==[[2,3,4,5]]

    new_tokens = block(sched,847,851)
    class Base:
        _needs_no_more_steps = function(sched,"_needs_no_more_steps")
        update_draft_token_ids = function(sched,"update_draft_token_ids")
        def schedule(self,throttle_prefills=False):
            request = self.running[0]
            if self._needs_no_more_steps(request):
                return None
            request.num_tokens_with_spec = request.num_tokens + len(request.spec_token_ids)
            scope = dict(request=request)
            exec(new_tokens, scope)
            n = min(self.capacity, scope["num_new_tokens"])
            assert n >= 0
            if n == 0:
                return None
            drafts = {}
            exec(select,dict(request=request,num_new_tokens=n,scheduled_spec_decode_tokens=drafts))
            step = NS(num_scheduled_tokens={"r":n},scheduled_spec_decode_tokens=drafts)
            self._update_after_schedule(step)
            return step

        def _update_after_schedule(self,step):
            pass

    with patch.dict(sys.modules,{"vllm.v1.core.sched.scheduler":NS(Scheduler=Base)}):
        cls = runpy.run_path(str(ROOT/"overlay/vllm/v1/core/sched/sm80_budget.py"))["SM80BudgetScheduler"]
    logging.getLogger(cls.__module__).setLevel(logging.ERROR)
    def trial(impl,pending,k,capacity,inflight):
        r = NS(request_id="r",num_tokens=31,num_computed_tokens=31-pending,
               num_output_placeholders=0,num_in_flight_tokens=inflight,is_finished=lambda:False,
               is_prefill_chunk=False,sampling_params=NS(temperature=0),spec_token_ids=[])
        s = impl()
        s.requests,s.running,s.capacity,s._owner,s._budget = {"r":r},[r],capacity,r,k
        s.num_sampled_tokens_per_step=1
        s.structured_output_manager=NS(trim_spec_tokens=lambda req,ids:ids[:])
        s.update_draft_token_ids(NS(req_ids=["r"],draft_token_ids=out.tolist()))
        step=s.schedule()
        if step is None:
            assert pending <= 0
            return 0
        n=step.num_scheduled_tokens["r"]
        ids=step.scheduled_spec_decode_tokens.get("r",[])
        if pending==1 and not inflight:
            assert ids == out[0,:min(k,capacity-1)].tolist()
        if ids:
            exec(count,dict(self=NS(model_state=NS(num_new_sampled_tokens_per_step=1)),
                 num_reqs=1,num_draft_tokens_per_req=np.array([len(ids)]),
                 num_scheduled_tokens_np=np.array([n])))
            # Execute the pinned advance, PP drain and rejection code.
            for accepted in range(len(ids)+1):
                for stale in (False,True):
                    req=NS(**vars(r))
                    scope=dict(self=s,request=req,num_scheduled_token=n,
                               num_tokens_scheduled=n,output_is_stale=stale,
                               scheduled_spec_token_ids=ids,
                               generated_token_ids=ids[:accepted]+[7])
                    exec(advance,scope)
                    assert req.num_in_flight_tokens==n
                    if stale:
                        # Preemption reset the frontier before this output arrived.
                        req.num_computed_tokens=11
                    exec(drain,scope)
                    exec(rollback,scope)
                    assert req.num_in_flight_tokens==0
                    assert scope["num_rejected"]==len(ids)-accepted
                    if stale:
                        assert req.num_computed_tokens==11
                    else:
                        assert req.num_tokens+accepted+1-req.num_computed_tokens==1
        return len(ids)
    try:
        trial(Base,0,4,5,1)
    except AssertionError as e:
        import traceback
        assert traceback.extract_tb(e.__traceback__)[-1].filename=="pinned_upstream"
    else:
        raise RuntimeError("control did not reach the worker assertion")
    widths=set()
    for pending in (-2,-1,0,1,2,7):
        for inflight in (0,1):
            if pending < 0 and not inflight:
                continue
            for k in (2,4):
                for capacity in range(1,7):
                    widths.add(trial(cls,pending,k,capacity,inflight))
    assert widths==set(range(5))
    print("Reproduced invalid control. 120 synthetic states passed. Draft widths",sorted(widths))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    p=argparse.ArgumentParser()
    p.add_argument("upstream",type=Path)
    replay(p.parse_args().upstream)
