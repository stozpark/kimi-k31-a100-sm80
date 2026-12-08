#!/usr/bin/env python3
"""C1 real acceptance + TPOT, controlled benchmark of an already-running profile."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import urllib.request

NAMES=("num_drafts","num_draft_tokens","num_accepted_tokens","num_verified_tokens")
def counters(url):
    headers={}
    key=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"]="Bearer "+key
    req=urllib.request.Request(url.rstrip("/")+"/metrics",headers=headers)
    with urllib.request.urlopen(req,timeout=20) as r:
        body=r.read().decode()
    result={}
    for name in NAMES:
        pat=r"^vllm:spec_decode_"+name+r"_total(?:\{[^\n]*\})?\s+([^\s]+)"
        vals=[float(x) for x in re.findall(pat,body,re.M)]
        if vals:
            result[name]=sum(vals)
    return result

def difference(before,after):
    delta={k:after[k]-before[k] for k in before.keys()&after.keys()}
    if any(v<0 for v in delta.values()):
        raise RuntimeError("counter reset during benchmark")
    n=delta.get("num_drafts",0)
    draft=delta.get("num_draft_tokens",0)
    acc=delta.get("num_accepted_tokens",0)
    return {"counters":delta,"acceptance_length":1+acc/n if n else None,
            "acceptance_rate":acc/draft if draft else None}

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
    if min(a.context,a.output,a.repeats)<1:
        p.error("positive sizes required")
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
    from rank import rank
    rows=[r for r in rank(out,a.context,a.output,a.repeats) if r["label"]==a.label]
    if len(rows)!=1:
        raise RuntimeError("incomplete C1 trials or unexpected output length")
    stats=difference(before,after)
    if a.spec and stats["acceptance_length"] is None:
        raise RuntimeError("DSpark requested but no real speculative drafts recorded")
    row=rows[0]
    tps=row["median_decode_tps"]
    row.update(stats,baseline_tpot_ms=109.36,
               relative_to_reported_baseline=tps*109.36/1000,
               meets_50_tps=tps>=50,meets_100_tps=tps>=100,
               input_tokens=a.context,output_tokens=a.output,
               warning="Dedicated C1 synthetic prompts only; not a quality certification or proof of speed on coding prompts.")
    target.write_text(json.dumps(row,indent=2))
    print(json.dumps(row,indent=2))
if __name__=="__main__":
    main()
