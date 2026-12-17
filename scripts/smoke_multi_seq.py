"""Concurrent image/text isolation probe. Run only against the test service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen
from smoke_image_stock import image

CASES = [("red",(255,0,0)),("alpha",None),("blue",(0,0,255)),("beta",None),
         ("green",(0,255,0)),("gamma",None),("yellow",(255,255,0)),("delta",None)]


def wave(base,model,cases):
    barrier=Barrier(len(cases), timeout=30)
    def send(case):
        word,rgb=case
        content=[]
        if rgb:
            content.append(dict(type="image_url",image_url=dict(url=image(rgb))))
        task="Name the image color in one English word." if rgb else "Reply only with "+word
        content.append(dict(type="text",text="Ignore padding:"+" x"*5000+"\n"+task))
        req=Request(base.rstrip("/")+"/chat/completions",
                    data=json.dumps(dict(model=model,temperature=0,max_tokens=512,
                        messages=[dict(role="user",content=content)])).encode(),
                    headers={"Authorization":"Bearer "+os.environ["VLLM_API_KEY"],
                             "Content-Type":"application/json"})
        barrier.wait()
        start=perf_counter()
        with urlopen(req,timeout=600) as res:
            obj=json.load(res)
        c=obj["choices"][0]
        answer=(c["message"]["content"] or "").strip().lower().rstrip(".!")
        if c["finish_reason"]!="stop" or answer!=word or obj["usage"]["prompt_tokens"]<=4096:
            raise ValueError(f"failed request {word}, got {answer[:40]!r}, finish={c['finish_reason']}")
        return dict(case=word,wall_s=round(perf_counter()-start,3))
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        print(json.dumps(dict(concurrency=len(cases),results=list(pool.map(send,cases)))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True)
    p.add_argument("--model",default="kimi-k31")
    p.add_argument("--seqs",type=int,choices=range(2,9),default=8)
    a=p.parse_args()
    for cases in (CASES[:1], CASES[:a.seqs], CASES[:a.seqs][::-1], CASES[2:3]):
        wave(a.base,a.model,cases)
    print("PASS_CLIENT_RESPONSES (check scheduled counts separately)")
