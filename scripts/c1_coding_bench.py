#!/usr/bin/env python3
"""Sequential C1 streaming benchmark using a local JSONL of representative prompts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import urllib.request
from profile_bench import counters, difference

def request(url,model,prompt,output,temperature,seed):
    payload={"model":model,"prompt":prompt,"max_tokens":output,
             "temperature":temperature,"seed":seed,"stream":True,
             "stream_options":{"include_usage":True},"ignore_eos":True}
    headers={"Content-Type":"application/json"}
    key=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key: headers["Authorization"]="Bearer "+key
    req=urllib.request.Request(url.rstrip("/")+"/v1/completions",
                               data=json.dumps(payload).encode(),headers=headers)
    start=time.monotonic()
    first=last=None
    usage=None
    chunks=0
    done=False
    with urllib.request.urlopen(req,timeout=1800) as response:
        for raw in response:
            if not raw.startswith(b"data:"): continue
            data=raw[5:].strip()
            if data==b"[DONE]":
                done=True
                break
            event=json.loads(data)
            if event.get("error"): raise RuntimeError("server stream error")
            if event.get("usage") is not None: usage=event["usage"]
            if any(c.get("text") for c in event.get("choices",[])):
                now=time.monotonic()
                if first is None: first=now
                last=now
                chunks+=1
    if not done or usage is None or usage.get("completion_tokens")!=output:
        raise RuntimeError("incomplete stream or unexpected output length")
    if first is None or last<=first or chunks<2 or output<2:
        raise RuntimeError("insufficient streamed text events to estimate decode")
    return {"input_tokens":usage["prompt_tokens"],"output_tokens":output,
            "ttft_text_ms":(first-start)*1000,"e2e_ms":(time.monotonic()-start)*1000,
            "stream_span_ms":(last-first)*1000,"text_chunks":chunks,
            "decode_tps_proxy":(output-1)/(last-first)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--prompts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--output",type=int,default=512)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--spec",action="store_true")
    p.add_argument("--dedicated-idle-server",action="store_true")
    a=p.parse_args()
    if not a.dedicated_idle_server: p.error("exclusive idle server required for counter deltas")
    if a.output<2 or a.repeats<1 or not math.isfinite(a.temperature) or a.temperature<0:
        p.error("invalid sizes or temperature")
    prompts=[json.loads(line) for line in a.prompts.read_text().splitlines() if line.strip()]
    if not prompts or any(not isinstance(x.get("prompt"),str) or not x["prompt"] for x in prompts):
        p.error("JSONL requires nonempty prompt strings")
    if a.out.exists(): p.error("output already exists")
    rows=[]
    for rep in range(a.repeats):
        for i,x in enumerate(prompts):
            prompt=x["prompt"]
            before=counters(a.url)
            row=request(a.url,a.model,prompt,a.output,a.temperature,a.seed+rep)
            # Wait briefly for the final metrics flush; exclusive server only.
            time.sleep(1)
            stats=difference(before,counters(a.url))
            if a.spec and stats["acceptance_length"] is None:
                raise RuntimeError("no measured speculation for request")
            row.update(stats,repeat=rep,prompt_index=i,
                       prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            rows.append(row)
    result={"temperature":a.temperature,"output":a.output,"rows":rows,
            "median_decode_tps_proxy":statistics.median(r["decode_tps_proxy"] for r in rows),
            "warning":"Text SSE span proxy only; chunks may contain multiple tokens or omit special tokens. Compare identical prompts/seeds, and use profile_bench for TPOT. No prompts or completion text persisted."}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))

if __name__=="__main__": main()
