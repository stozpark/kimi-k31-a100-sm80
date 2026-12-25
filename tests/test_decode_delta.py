"""Stdlib CPU regression: actual collectors, SSE parser, matching and trace gate."""
import ast
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import bench_multi_seq as bench
import compare_multi_seq as multi
import decode_delta as dd
import decode_trace as dt
import install_decode_trace as install
import launch
from stock_delta import digest


def step(t, alt, lead=-.3, other=-1.5):
    return dict(selected=str(t),logprobs={str(t):lead,str(alt):other})


def row(ids,steps=None,rid="req",n=8,cached=0,finish="stop"):
    return dict(ids=ids,steps=steps or [step(t,t+100) for t in ids],n=n,
                cached=cached,response_id=rid,finish=finish,prompt_sha256=digest(list(range(n))))


def response(prompt,ids,request_id,cache=0,limit=4):
    return dict(id="cmpl-"+request_id,usage=dict(prompt_tokens=len(prompt),completion_tokens=len(ids),
                prompt_tokens_details=dict(cached_tokens=cache)),choices=[dict(
                prompt_token_ids=prompt,token_ids=ids,finish_reason="length" if len(ids)==limit else "stop",
                logprobs=dict(tokens=[f"token_id:{i}" for i in ids],token_logprobs=[-.3]*len(ids),
                             top_logprobs=[{f"token_id:{i}":-.3,f"token_id:{i+100}":-1.5} for i in ids]))])


def trace_event(rid,pos,raw,computed,before,*,spec=None,cached=False):
    return dict(schema=1,request_id=rid,position=pos,generated=raw,emitted=raw,
                scheduled=1 if spec is None else spec["scheduled"]+1,
                scheduled_drafts=0 if spec is None else spec["scheduled"],spec=spec,
                batch_requests=1,graph_mode="FULL",graph_unpadded=1,graph_padded=1,
                stale=False,before=[before,0],computed=computed,placeholders=0,in_flight=0,
                output_tokens=pos+len(raw),prompt_tokens=8,block_counts=[2,1],block_fingerprints=["0"*64,"1"*64],mm_ids=[],mm_layout=[],
                prefix_enabled=cached,publish=computed)


class Decode(unittest.TestCase):
    def test_actual_first_difference_and_history(self):
        x=row([10,20,30],[step(10,11),step(20,21),step(30,31)],rid="a")
        y=row([10,21,31],[step(10,11),step(21,20),step(31,30)],rid="b")
        report=dd.compare_sequences([x]*5,[y]*5,5,0,0)
        self.assertEqual(report["status"],"EXCEEDS_OBSERVED_AA")
        self.assertEqual([m["position"] for m in report["common_histories"]],[0,1])
        self.assertEqual((report["unmatched_stock_histories"],report["unmatched_candidate_histories"]),(1,1))
        r=report["stock_candidate_ab"]["first_differences"][0]
        self.assertEqual((r["position"],r["left_id"],r["right_id"]),(1,20,21))
        self.assertAlmostEqual(r["gap_delta_nat"],2.4)
        self.assertEqual(r["left_scores"],{"20":-.3,"21":-1.5})
        self.assertEqual(r["right_scores"],{"20":-1.5,"21":-.3})
        self.assertEqual(report["stock_aa"]["mismatches"],0)
        self.assertEqual(report["stock_candidate_ab"]["mismatches"],25)

    def test_same_ids_score_drift_and_equal(self):
        x=row([10,20,30])
        y=copy.deepcopy(x)
        self.assertEqual(dd.compare_sequences([x]*5,[y]*5,5,0,0)["status"],"NO_EXCESS_OBSERVED")
        y["steps"][2]["logprobs"]["130"]=-2.
        r=dd.compare_sequences([x]*5,[y]*5,5,0,0)
        self.assertEqual(r["status"],"EXCEEDS_OBSERVED_AA")
        self.assertEqual(r["stock_candidate_ab"]["mismatches"],0)

    def test_stock_variability_not_automatically_candidate_failure(self):
        x=row([10,20],[step(10,11),step(20,21)])
        y=row([10,21],[step(10,11),step(21,20)])
        self.assertEqual(dd.compare_sequences([x,y]*3,[x,y]*3,2,0,0)["status"],"NO_EXCESS_OBSERVED")

    def test_missing_anchor_and_length(self):
        a=row([10,20],[step(10,11),step(20,22)])
        b=row([10,21],[step(10,11),step(21,23)])
        self.assertEqual(dd.first_difference(a,b)["logprob_status"],"MISSING_ANCHOR")
        b=row([10],[step(10,11)])
        r=dd.first_difference(a,b)
        self.assertEqual((r["kind"],r["position"],r["right_id"]),("length",1,None))
        b=copy.deepcopy(a); b["finish"]="length"
        self.assertEqual(dd.first_difference(a,b)["kind"],"finish")

    def test_exact_prompt_ids_and_score_alignment(self):
        prompt=[1,2,3]; body=response(prompt,[4,5],"test")
        self.assertEqual(dd.parse_completion(body,prompt,4)["ids"],[4,5])
        with self.assertRaisesRegex(ValueError,"prompt/output IDs"):
            dd.parse_completion(body,[2,1,3],4)
        body["choices"][0]["logprobs"]["tokens"][1]="token_id:6"
        with self.assertRaisesRegex(ValueError,"match emitted"):
            dd.parse_completion(body,prompt,4)
        body=response(prompt,[4,5],"test")
        body["choices"][0]["logprobs"]["token_logprobs"][0]=-9999.
        body["choices"][0]["logprobs"]["top_logprobs"][0]["token_id:4"]=-9999.
        with self.assertRaises(ValueError):
            dd.parse_completion(body,prompt,4)

    def test_real_local_http_cli(self):
        # Real HTTP requests, no GPU, deterministic synthetic completions.
        state={"mode":"off","cached":False,"reset_ok":True,"candidate":False}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path=="/reset_prefix_cache":
                    state["cached"]=False
                    body={"success":state["reset_ok"]}
                else:
                    if self.path!="/v1/completions" or data["max_tokens"]!=4:
                        self.send_error(400); return
                    ids=[10,21,30,40] if state["candidate"] else [10,20,30,40]
                    hit=5 if state["mode"]=="on" and state["cached"] else 0
                    state["cached"]=True
                    body=response(data["prompt"],ids,data["request_id"],hit)
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(body).encode())
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(thread.join);self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); prompt=d/"cases.json"; prompt.write_text(json.dumps([dict(id="p",ids=list(range(8)))]))
            base=[sys.executable,str(ROOT/"scripts/decode_delta.py")]
            def collect(name,arm,cache):
                return subprocess.run(base+["collect","--url",f"http://127.0.0.1:{server.server_port}",
                    "--model","kimi","--cases",str(prompt),"--control-id","test","--run-id",name,
                    "--output",str(d/name),"--arm",arm,"--cache",cache,"--spec","0",
                    "--repeats","5","--max-tokens","4","--graph","decode","--paired-cache","--min-cached","5",
                    "--allow-prefix-reset"],capture_output=True,text=True)
            a=collect("a","stock","off");self.assertEqual(a.returncode,0,a.stderr)
            state.update(mode="on",candidate=True)
            b=collect("b","candidate","on");self.assertEqual(b.returncode,0,b.stderr)
            r=dd.compare(d/"a",d/"b")
            self.assertEqual(r["status"],"EXCEEDS_OBSERVED_AA")
            self.assertEqual(r["cases"]["p"]["cold"]["cached_candidate"],[0]*5)
            self.assertEqual(r["cases"]["p"]["warm"]["cached_candidate"],[5]*5)
            self.assertEqual(r["runtime_stock"]["status"],"NOT_EVALUATED")
            cli=subprocess.run(base+["compare","--stock",str(d/"a"),"--candidate",str(d/"b")],
                               capture_output=True,text=True)
            self.assertEqual(cli.returncode,1,cli.stderr)
            self.assertEqual(dd.replay_cases(d/"a",d/"b",prompt,d/"replay.json"),1)
            self.assertEqual(json.loads((d/"replay.json").read_text())[0]["ids"],list(range(8))+[10])
            lines=(d/"b").read_text().splitlines()
            (d/"partial").write_text("\n".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError,"incomplete capture"):
                dd.compare(d/"a",d/"partial")
            (d/"duplicate").write_text("\n".join(lines+[lines[0]]))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                dd.compare(d/"a",d/"duplicate")
            state["reset_ok"]=False
            fail=collect("bad","candidate","on")
            self.assertEqual(fail.returncode,2)
            self.assertIn("cache reset failed",fail.stderr)


class Trace(unittest.TestCase):
    def fixture(self):
        req=row([10,20,30],rid="cmpl-test")
        s=dict(drafted=4,verified=4,scheduled=4,accepted=1,rejected=3,sampled=1,runner_reported=True,after=[10,0])
        events=[trace_event("cmpl-test-0",0,[10],8,8),
                trace_event("cmpl-test-0",1,[20,30],10,13,spec=s)]
        req["metrics"]=dict(speculative_decoding=dict(num_spec_tokens=4,num_spec_steps=1,
            num_accepted_draft_tokens=1,num_draft_tokens=4,num_verified_draft_tokens=4,
            acceptance_histogram=[0,1,0,0,0],per_step_accepted=[1],per_step_drafted=[4],per_step_verified=[4]))
        return req,events

    def joined(self,req,events,graph=None):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"engine.log"
            p.write_text("".join("INFO "+dt.MARKER+json.dumps(e)+"\n" for e in events))
            return dt.join([req],[p],4,"off",graph)

    def test_real_counts_and_first_divergence_attachment(self):
        req,events=self.fixture()
        r=self.joined(req,events)
        self.assertEqual(r["status"],"OBSERVED_SCHEDULER_INVARIANTS_PASS",r)
        self.assertEqual((r["accepted"],r["rejected"]),(1,3))
        self.assertEqual(dt.at_position(events,2)["preceding_step"]["position"],0)
        self.assertEqual(dt.at_position(events,1)["containing_step"]["spec"]["rejected"],3)

    def test_graph_provenance_and_missing_counts(self):
        req,events=self.fixture()
        good=self.joined(req,events,"decode")
        self.assertEqual(good["status"],"OBSERVED_SCHEDULER_INVARIANTS_PASS")
        self.assertEqual(good["recurrent_graph_modes"],{"FULL":1})
        self.assertEqual(self.joined(req,events,"eager")["status"],"FAIL")
        events[1]["graph_mode"]="NONE"
        self.assertEqual(self.joined(req,events,"decode")["status"],"INCONCLUSIVE")
        self.assertEqual(self.joined(req,events,"eager")["status"],"OBSERVED_SCHEDULER_INVARIANTS_PASS")
        events[1]["spec"]["runner_reported"]=False
        self.assertEqual(self.joined(req,events,"eager")["status"],"INCONCLUSIVE")

    def test_first_difference_join(self):
        req,events=self.fixture()
        other=row([10,20,31],rid="other")
        r=dd.compare_sequences([req]*2,[other]*2,2,0,0)
        report={"cases":{"test":{"single":r}}}
        dt.annotate(report,[self.joined(req,events)])
        d=r["stock_candidate_ab"]["first_differences"][0]
        self.assertEqual(d["left_scheduler"]["containing_step"]["spec"]["rejected"],3)
        self.assertIsNone(d["right_scheduler"])

    def test_rollback_and_cache_invariant_failure(self):
        req,events=self.fixture()
        events[1]["spec"]["after"]=[11,0]
        self.assertEqual(self.joined(req,events)["status"],"FAIL")
        req,events=self.fixture();events[1]["publish"]=13
        self.assertEqual(self.joined(req,events)["status"],"FAIL")

    def test_missing_or_ambiguous_and_missing_metrics(self):
        req,events=self.fixture()
        self.assertEqual(self.joined(req,[])["status"],"INCONCLUSIVE")
        req["metrics"]=None
        self.assertEqual(self.joined(req,events)["status"],"INCONCLUSIVE")
        req,events=self.fixture();req["metrics"]["speculative_decoding"]["num_draft_tokens"]=99
        self.assertEqual(self.joined(req,events)["status"],"FAIL")
        req,events=self.fixture()
        extra=copy.deepcopy(events[0]);extra["request_id"]="cmpl-test-1"
        self.assertEqual(self.joined(req,events+[extra])["status"],"INCONCLUSIVE")

    def test_stale_no_rollback_and_stop_trim(self):
        _,events=self.fixture();e=events[1]
        e["stale"]=True;e["spec"]["after"]=[13,0];e["computed"]=13;e["publish"]=None
        dt.validate_event(e)
        e["spec"]["after"]=[10,0]
        with self.assertRaisesRegex(ValueError,"rollback"):
            dt.validate_event(e)
        _,events=self.fixture();e=events[1]
        e.update(emitted=[20],output_tokens=2,computed=9,publish=9)
        dt.validate_event(e)

    def test_pinned_injection_and_actual_rollback_source(self):
        with self.assertRaisesRegex(ValueError,"exact pinned"):
            install.inject(b"not scheduler")
        pinned=os.environ.get("KIMI_PINNED_SOURCE")
        if not pinned:
            self.skipTest("set KIMI_PINNED_SOURCE for pinned-source replay")
        text=install.inject((Path(pinned)/install.SCHEDULER).read_bytes())
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),install.TRACE_SHA256)
        # Execute the *actual* patched scheduler speculative branch, including
        # pinned rollback assignments, over widths, acceptance, and stale state.
        tree=ast.parse(text)
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
                  ast.unparse(n.test).startswith("scheduled_spec_token_ids and "))
        code=compile(ast.Module(body=[node],type_ignores=[]),"injected_scheduler","exec")
        for width in range(1,5):
            for accepted in range(width+1):
                for stale in (False,True):
                    request=NS(num_computed_tokens=100,num_output_placeholders=20,spec_decode_metrics=None)
                    scope=dict(request=request,output_is_stale=stale,_sm80_trace=True,
                               scheduled_spec_token_ids=list(range(width)),generated_token_ids=list(range(accepted+1)),
                               self=NS(num_sampled_tokens_per_step=1,make_spec_decoding_stats=lambda *a,**k:None),
                               num_drafted_tokens_per_req=None,spec_decoding_stats=None,int=int)
                    exec(code,scope)
                    spec=scope["_sm80_spec"]
                    self.assertEqual(spec["rejected"],width-accepted)
                    self.assertEqual(spec["after"],[100,20] if stale else [100-width+accepted,20-width+accepted])


def sse_event(ids,prompt=None,usage=None,finish=None,bad=False):
    event=dict(id="chatcmpl-req",choices=[])
    if prompt is not None:
        event["prompt_token_ids"]=prompt
    if ids:
        event["choices"]=[dict(delta={"content":"red"},token_ids=ids,finish_reason=finish,
             logprobs={"content":[dict(token=f"token_id:{t+int(bad)}",logprob=-.3,top_logprobs=[
                 dict(token=f"token_id:{t}",logprob=-.3),dict(token=f"token_id:{t+100}",logprob=-1.5)]) for t in ids]})]
    if usage is not None:
        event["usage"]=usage
    return b"data: "+json.dumps(event).encode()


class Multi(unittest.TestCase):
    def test_stream_multiple_tokens_one_chunk(self):
        events=[sse_event([],prompt=[1,2,3]),sse_event([7,8]),sse_event([9],finish="stop"),
                sse_event([],usage=dict(prompt_tokens=3,completion_tokens=3)),b"data: [DONE]"]
        r=bench.stream(events,True)
        self.assertEqual(r["ids"],[7,8,9])
        self.assertEqual(r["steps"][1]["selected"],"8")
        with self.assertRaises(ValueError):
            bench.stream(events[:-1],True)
        events[1]=sse_event([7,8],bad=True)
        with self.assertRaises(ValueError):
            bench.stream(events,True)

    def test_first_difference_aa_same_history_and_no_wrong_history(self):
        x=row([10,20],[step(10,11),step(20,21)])
        y=copy.deepcopy(x)
        u=row([10,21],[step(10,11),step(21,20)])
        d=multi.decode_details([x,y,u,u])
        self.assertEqual(d["ab"]["aa_at_same_history"]["gap_abs_max"],0)
        self.assertAlmostEqual(d["ab"]["ab_at_same_history"]["gap_abs_max"],2.4)
        y=row([11,20])
        d=multi.decode_details([x,y,u,u])
        self.assertEqual(d["ab"]["aa_coverage"],"INCONCLUSIVE")

    def make_run(self,arm,prefix=False,flip=False):
        waves={}
        for count in (1,2,4,8):
            for j in range(10):
                for phase in multi.PHASES:
                    rows=[]
                    for i in range(count):
                        image=i%2==0
                        expected=multi.CASES[(i+2)%8 if image and phase.startswith("changed") else i][0]
                        warm=phase.endswith("repeat") or not image and phase=="changed"
                        t=21 if flip else 20
                        r=row([10,t],[step(10,11),step(t,41-t)],rid=f"{arm}-{count}-{j}-{phase}-{i}",n=5100,cached=4480 if prefix and warm else 0)
                        payload=digest([count,j,i,phase.startswith("changed") if image else False])
                        r.update(image=image,expected=expected,answer=expected,payload_sha256=payload)
                        rows.append(r)
                    waves[f"{count}/{j}/{phase}"]=dict(rows=rows)
        return dict(run_id=arm,model="kimi",nonce="test",repeats=10,prefix=prefix,
                    valid=True,decode_logprobs=True,spec=4,graph="decode",waves=waves)

    def test_complete_multi_matrix_constant_excess_and_prompt_mismatch(self):
        a,b=self.make_run("a"),self.make_run("b",True,True)
        r=multi.compare(a,b)["C8/repeat/image"]
        self.assertEqual((r["aa"],r["ab"],r["bb"]),(0,40,0))
        self.assertEqual(r["status"],"REVIEW_EXCESS")
        self.assertIsNone(r["bootstrap95"])
        self.assertEqual(r["first_differences"][0]["ab"]["position"],1)
        b["waves"]["8/0/repeat"]["rows"][0]["prompt_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"prompt or multimodal"):
            multi.compare(a,b)

    def test_multi_same_ids_score_drift(self):
        a,b=self.make_run("a"),self.make_run("b")
        b["waves"]["8/0/cold"]["rows"][0]["steps"][1]["logprobs"]["21"]=-2.5
        r=multi.compare(a,b)["C8/cold/image"]
        self.assertEqual(r["ab"],0)
        self.assertEqual(r["logprob_gate"],"REVIEW_OBSERVED_EXCESS")

    def test_launch_opt_in_only(self):
        args="--layout 4n-tp8-pp4 --rank 0 --head local --model x".split()
        a=launch.command(launch.parser().parse_args(args))
        b=launch.command(launch.parser().parse_args(args+["--decode-qualification"]))
        self.assertNotIn("--per-request-spec-decode-metrics",a)
        self.assertIn("--enable-prompt-tokens-details",b)
        self.assertIn("--per-request-spec-decode-metrics",b)
        with self.assertRaisesRegex(ValueError,"loopback"):
            launch.command(launch.parser().parse_args(args+["--decode-qualification","--bind","0.0.0.0"]))


if __name__=="__main__":
    unittest.main()
