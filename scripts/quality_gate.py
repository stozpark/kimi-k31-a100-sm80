#!/usr/bin/env python3
"""Fail-closed paired greedy token/logprob gate; no model text saved.

This is a finite regression test, not a proof of distribution equality or
a full model benchmark. Reference may be the original supported GPU server
or the same-image control. Requires vLLM token-ID response extensions.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.request


def request(url,model,prompt,n,seed,key):
    body=dict(model=model,prompt=prompt,max_tokens=n,temperature=0,top_p=1,
              top_k=-1,seed=seed,ignore_eos=True,stream=False,logprobs=5,
              return_token_ids=True,return_tokens_as_token_ids=True)
    headers={"Content-Type":"application/json"}
    if key: headers["Authorization"]="Bearer "+key
    req=urllib.request.Request(url.rstrip("/")+"/v1/completions",
                              data=json.dumps(body).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=1800) as res:
        doc=json.load(res)
    choices=doc.get("choices",[])
    if len(choices)!=1:
        raise ValueError("expected one completion")
    c=choices[0]
    tokens=c.get("token_ids")
    inp=c.get("prompt_token_ids")
    logs=c.get("logprobs") or {}
    values=logs.get("token_logprobs")
    tops=logs.get("top_logprobs")
    if not (isinstance(inp,list) and inp and isinstance(tokens,list) and len(tokens)==n
            and all(type(t)==int and t>=0 for t in inp+tokens)
            and isinstance(values,list) and len(values)==n
            and isinstance(tops,list) and len(tops)==n
            and c.get("finish_reason")=="length"
            and doc.get("usage",{}).get("completion_tokens")==n):
        raise ValueError("incomplete token-ID/logprob coverage")
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in values):
        raise ValueError("non-finite token logprob")
    for t in tops:
        if not isinstance(t,dict) or len(t)<5 or any(not isinstance(k,str) or not isinstance(v,(int,float)) or not math.isfinite(v) for k,v in t.items()):
            raise ValueError("invalid top-5 logprob coverage")
    return inp,tokens,values,tops


def compare(ref,candidate,atol):
    a,ta,la,ka=ref
    b,tb,lb,kb=candidate
    same_input=a==b
    same_tokens=ta==tb
    same_topk=all(set(x)==set(y) for x,y in zip(ka,kb))
    # Scores are only comparable under the same autoregressive history.
    error=None
    if same_input and same_tokens and same_topk:
        error=max([abs(x-y) for x,y in zip(la,lb)]+[
            abs(x[k]-y[k]) for x,y in zip(ka,kb) for k in x])
    return dict(pass_gate=same_input and same_tokens and same_topk and error is not None and error<=atol,
                prompt_tokens_equal=same_input,generated_tokens_equal=same_tokens,
                top5_support_equal=same_topk,max_logprob_error=error,
                first_different_token=next((i for i,(x,y) in enumerate(zip(ta,tb)) if x!=y),None),
                input_tokens=len(a),output_tokens=len(ta))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-url",required=True)
    p.add_argument("--candidate-url",required=True)
    p.add_argument("--reference-model",default="kimi-k31")
    p.add_argument("--candidate-model",default="kimi-k31")
    p.add_argument("--reference-label",required=True,help="exact checkpoint/runtime/flags provenance")
    p.add_argument("--candidate-label",required=True)
    p.add_argument("--prompts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--output",type=int,default=128)
    p.add_argument("--atol",type=float,default=0.,help="predeclared logprob bound; exact by default")
    a=p.parse_args()
    if a.out.exists(): p.error("output already exists")
    if a.reference_url.rstrip("/")==a.candidate_url.rstrip("/"):
        p.error("use distinct reference and candidate endpoints")
    if a.output<32 or not math.isfinite(a.atol) or a.atol<0: p.error("invalid output or tolerance")
    prompts=[json.loads(l)["prompt"] for l in a.prompts.read_text().splitlines() if l.strip()]
    if len(prompts)<8 or any(not isinstance(x,str) or not x for x in prompts) or len(set(prompts))!=len(prompts):
        p.error("need >=8 unique nonempty representative prompts")
    rows=[]
    for i,prompt in enumerate(prompts):
        row=dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),index=i)
        try:
            ref=request(a.reference_url,a.reference_model,prompt,a.output,2027+i,os.getenv("REFERENCE_API_KEY"))
            candidate=request(a.candidate_url,a.candidate_model,prompt,a.output,2027+i,os.getenv("CANDIDATE_API_KEY"))
            row.update(compare(ref,candidate,a.atol))
        except Exception as exc:
            row.update(pass_gate=False,error_type=type(exc).__name__)
        rows.append(row)
    report=dict(pass_gate=all(r["pass_gate"] for r in rows),rows=rows,
                reference=a.reference_label,candidate=a.candidate_label,
                atol=a.atol,output=a.output,
                scope="finite greedy token IDs and logprobs only; stochastic and task-level quality still require validation")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f: json.dump(report,f,indent=2)
    print("PASS" if report["pass_gate"] else "FAIL",a.out)
    if not report["pass_gate"]: raise SystemExit(1)


if __name__=="__main__": main()
