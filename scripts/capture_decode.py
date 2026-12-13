#!/usr/bin/env python3
"""Trigger one bounded CUDA profile on an already-running exclusive C1 server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request


def prepare(payload):
    if not isinstance(payload,dict): raise ValueError('request must be a JSON object')
    ids=payload.get('prompt')
    if not isinstance(ids,list) or not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError('prompt must be one exact token-ID list')
    output=payload.get('max_tokens')
    if type(output) is not int or output<2 or not isinstance(payload.get('model'),str) or not payload['model']:
        raise ValueError('explicit model and max_tokens>=2 required')
    if payload.get('n',1)!=1 or payload.get('best_of',1)!=1 or payload.get('add_special_tokens') is not False or payload.get('ignore_eos') is not True:
        raise ValueError('require n=1, best_of=1, add_special_tokens=false, ignore_eos=true')
    if payload.get('truncate_prompt_tokens') is not None or payload.get('echo',False):
        raise ValueError('no prompt truncation or echo')
    if payload.get('return_token_ids') or payload.get('logprobs') is not None:
        raise ValueError('avoid extra token-ID/logprob serialization in trace')
    request=dict(payload,stream=True,stream_options={'include_usage':True})
    digest=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return request,digest


def post(base,path,payload,timeout):
    headers={'Content-Type':'application/json'}
    key=os.environ.get('VLLM_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if key: headers['Authorization']='Bearer '+key
    req=urllib.request.Request(base.rstrip('/')+path,data=json.dumps(payload,allow_nan=False).encode(),headers=headers,method='POST')
    return urllib.request.urlopen(req,timeout=timeout)


def stream_usage(response,expected_input,expected_output):
    usage=None; done=False; finished=False; chunks=0
    for raw in response:
        line=raw.decode('utf-8').rstrip('\r\n')
        if not line or line.startswith(':'): continue
        if not line.startswith('data:'): raise ValueError('unexpected SSE record')
        data=line[5:].strip()
        if data=='[DONE]':
            done=True; break
        obj=json.loads(data)
        if obj.get('error'): raise RuntimeError('server reported stream error')
        if obj.get('usage') is not None:
            if usage is not None: raise ValueError('duplicate usage record')
            usage=obj['usage']
        for choice in obj.get('choices',[]):
            if choice.get('index')!=0: raise ValueError('unexpected completion choice')
            chunks+=1
            if choice.get('finish_reason') is not None: finished=True
    if not done or not finished or chunks==0 or not isinstance(usage,dict):
        raise ValueError('incomplete generation stream or missing server usage')
    if (usage.get('prompt_tokens')!=expected_input or usage.get('completion_tokens')!=expected_output
            or usage.get('total_tokens')!=expected_input+expected_output):
        raise ValueError('actual server usage differs from requested lengths')
    return dict(prompt_tokens=expected_input,completion_tokens=expected_output,choice_chunks=chunks)


def capture(base,payload,label,delay,steps,timeout):
    request,digest=prepare(payload)
    with post(base,'/start_profile',dict(profile_prefix=label,delay_iterations=delay,max_iterations=steps),timeout) as r:
        if r.status!=200: raise RuntimeError('start_profile failed')
    try:
        start=time.perf_counter()
        with post(base,'/v1/completions',request,timeout) as r:
            evidence=stream_usage(r,len(request['prompt']),request['max_tokens'])
        elapsed=time.perf_counter()-start
    finally:
        # The profiler is explicitly stopped even when generation fails.
        with post(base,'/stop_profile',{},timeout) as r:
            if r.status!=200: raise RuntimeError('stop_profile failed')
    return dict(label=label,request_sha256=digest,delay_iterations=delay,max_iterations=steps,
                **evidence,profiled_request_wall_s=elapsed,status='CAPTURE_REQUEST_COMPLETE',
                warning='Diagnostic profiled request, not production speed. Inspect actual NVTX phase and all node exports; a successful request does not establish capture completeness.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--delay-iterations',type=int,required=True)
    p.add_argument('--max-iterations',type=int,default=20)
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--exclusive-server',action='store_true',help='confirm dedicated idle server; no concurrent requests')
    a=p.parse_args()
    if (not a.exclusive_server or a.delay_iterations<0 or min(a.max_iterations,a.timeout)<1
            or not a.label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.label)
            or a.out.exists()): p.error('exclusive server, valid capture parameters and fresh output required')
    result=capture(a.url,json.loads(a.request.read_text()),a.label,a.delay_iterations,a.max_iterations,a.timeout)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(a.out)


if __name__=='__main__': main()
