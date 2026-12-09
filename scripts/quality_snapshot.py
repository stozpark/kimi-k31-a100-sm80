#!/usr/bin/env python3
"""Sequential reference/candidate gate for one 24-GPU cluster.

Snapshots store token IDs and logprobs locally (mode 0600). Token IDs can
reconstruct text; do not share these snapshots or use secret prompts.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from quality_gate import request, compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["capture","compare"],required=True)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="kimi-k31")
    p.add_argument("--label",required=True)
    p.add_argument("--prompts",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--output",type=int,default=128)
    p.add_argument("--atol",type=float,default=0.)
    a=p.parse_args()
    if a.output<32 or not math.isfinite(a.atol) or a.atol<0:
        p.error("invalid output length or logprob tolerance")
    prompts=[json.loads(l)["prompt"] for l in a.prompts.read_text().splitlines() if l.strip()]
    if len(prompts)<8 or any(not isinstance(x,str) or not x for x in prompts) or len(set(prompts))!=len(prompts):
        p.error("need >=8 unique nonempty prompts")
    hashes=[hashlib.sha256(x.encode()).hexdigest() for x in prompts]
    key=os.getenv("VLLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if a.mode=="capture":
        if a.snapshot.exists(): p.error("snapshot exists")
        records=[request(a.url,a.model,x,a.output,2027+i,key) for i,x in enumerate(prompts)]
        doc=dict(version=1,reference=a.label,output=a.output,prompt_hashes=hashes,records=records)
        a.snapshot.parent.mkdir(parents=True,exist_ok=True)
        fd=os.open(a.snapshot,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f: json.dump(doc,f,allow_nan=False)
        print("REFERENCE_CAPTURED",len(records))
        return
    if a.out is None or a.out.exists(): p.error("provide a fresh --out path")
    ref=json.loads(a.snapshot.read_text())
    if (ref.get("version")!=1 or ref.get("output")!=a.output
            or ref.get("prompt_hashes")!=hashes
            or len(ref.get("records",[]))!=len(prompts)
            or a.label==ref.get("reference")):
        p.error("reference snapshot mismatch or candidate label not distinct")
    rows=[]
    for i,x in enumerate(prompts):
        row=dict(index=i,prompt_sha256=hashes[i])
        try:
            result=request(a.url,a.model,x,a.output,2027+i,key)
            row.update(compare(ref["records"][i],result,a.atol))
        except Exception as exc:
            row.update(pass_gate=False,error_type=type(exc).__name__)
        rows.append(row)
    report=dict(pass_gate=all(r["pass_gate"] for r in rows),rows=rows,
                reference=ref["reference"],candidate=a.label,atol=a.atol,
                output=a.output,scope="finite greedy token IDs and logprob regression; not a proof of overall model equivalence")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
    print("PASS" if report["pass_gate"] else "FAIL",a.out)
    if not report["pass_gate"]: raise SystemExit(1)


if __name__=="__main__": main()
