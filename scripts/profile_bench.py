#!/usr/bin/env python3
"""C1 real acceptance + TPOT, controlled benchmark of an already-running profile."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import urllib.request

from c1_metrics import parse_metrics, position_profile
from c1_evidence import load_trials, observed_lengths
def counters(url):
    headers={}
    key=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"]="Bearer "+key
    req=urllib.request.Request(url.rstrip("/")+"/metrics",headers=headers)
    with urllib.request.urlopen(req,timeout=20) as r:
        body=r.read().decode()
    return parse_metrics(body)

def difference(before,after):
    delta={k:after[k]-before[k] for k in before.keys()&after.keys()}
    if any(not math.isfinite(v) or v<0 for v in delta.values()):
        raise RuntimeError("counter reset or invalid value during benchmark")
    required={"num_drafts","num_draft_tokens","num_accepted_tokens"}
    missing=sorted(required-set(delta))
    n=delta.get("num_drafts")
    draft=delta.get("num_draft_tokens")
    acc=delta.get("num_accepted_tokens")
    if not missing and (acc>draft or (not n and (draft or acc))):
        raise RuntimeError("inconsistent speculative counters")
    return {"counters":delta,"missing_spec_counters":missing,
            "acceptance_by_position":position_profile(delta) if not missing else None,
            "acceptance_length":1+acc/n if not missing and n else None,
            "acceptance_rate":acc/draft if not missing and draft else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--out",default="reports")
    p.add_argument("--context",type=int,default=4096)
    p.add_argument("--output",type=int,default=512)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--spec",action="store_true",help="require real speculative activity")
    a=p.parse_args()
    if min(a.context,a.repeats)<1 or a.output<2:
        p.error("positive context/repeats and at least two output tokens required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.label):
        p.error("invalid label")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    target=out/(a.label+"-summary.json")
    if target.exists():
        p.error("label already exists")
    before=counters(a.url)
    env=dict(os.environ)
    if env.get("VLLM_API_KEY"):
        env["OPENAI_API_KEY"]=env["VLLM_API_KEY"]
    root=Path(__file__).resolve().parent
    subprocess.run([sys.executable,str(root/"bench.py"),"--model",a.model,
       "--url",a.url,"--label",a.label,"--out",str(out),"--contexts",str(a.context),
       "--concurrency","1","--output",str(a.output),"--repeats",str(a.repeats)],
       check=True,env=env)
    after=counters(a.url)
    trials=load_trials(out,a.label,a.context,a.output,a.repeats)
    lengths=observed_lengths(trials)
    row=dict(label=a.label,context=a.context,repeats=a.repeats,
             median_decode_tps=1000/statistics.median(r["median_tpot_ms"] for r in trials),
             p95_tpot_ms=statistics.median(r["p95_tpot_ms"] for r in trials),
             median_ttft_ms=statistics.median(r["median_ttft_ms"] for r in trials),
             p95_ttft_ms=statistics.median(r["p95_ttft_ms"] for r in trials),
             **lengths)
    stats=difference(before,after)
    if a.spec and stats["missing_spec_counters"]:
        raise RuntimeError("missing required DSpark counters: "+repr(stats["missing_spec_counters"]))
    if a.spec and stats["acceptance_length"] is None:
        raise RuntimeError("DSpark requested but no real speculative drafts recorded")
    tps=row["median_decode_tps"]
    acc=stats["acceptance_length"]
    if acc is not None:
        stats.update(cycle_proxy_ms=(1000/tps)*acc,
                     target_30_cycle_ms_at_same_acceptance=(1000/30)*acc,
                     target_30_required_cycle_reduction=max(0.,1-tps/30),
                     target_50_cycle_ms_at_same_acceptance=20*acc,
                     target_50_required_cycle_reduction=max(0.,1-tps/50),
                     cycle_warning="Median TPOT times pooled mean acceptance is a proxy, not measured NCCL or step latency.")
    row.update(stats,baseline_tpot_ms=109.36,
               relative_to_reported_baseline=tps*109.36/1000,
               meets_30_tps=tps>=30,meets_50_tps=tps>=50,meets_100_tps=tps>=100,
               requested_input_tokens=a.context,
               input_tokens=lengths["observed_input_tokens_min"] if lengths["observed_input_tokens_min"]==lengths["observed_input_tokens_max"] else None,
               output_tokens=a.output,
               warning="Dedicated C1 synthetic prompts only; input_lens can fall back to dataset counts if server usage is missing. Spec counter delta covers the whole bench invocation, not only timed requests. Not quality certification or proof of speed on coding prompts.")
    with target.open("x") as f:
        json.dump(row,f,indent=2,allow_nan=False)
    print(json.dumps(row,indent=2))
if __name__=="__main__":
    main()
