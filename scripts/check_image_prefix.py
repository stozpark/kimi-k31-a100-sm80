"""Run first against prefix-off, then against prefix-on with the saved reference."""
import argparse
import json
import os
from pathlib import Path
import secrets
import urllib.request
from smoke_image_stock import image

CASES = [("red", (255,0,0)), ("red", (255,0,0)), ("blue", (0,0,255)),
         ("blue", (0,0,255)), ("red", (255,0,0)), ("alpha", None),
         ("alpha", None), ("beta", None)]


RED, BLUE, GREEN = (255,0,0), (0,0,255), (0,255,0)
MULTI = [("blue",(RED,BLUE)), ("blue",(RED,BLUE)), ("green",(RED,GREEN)),
         ("red",(BLUE,RED)), ("green",(RED,GREEN))]


def content_for(i, word, rgb, nonce):
    if i < len(CASES):
        content = [dict(type="text", text="Ignore test label "+nonce)]
        if rgb:
            content.append(dict(type="image_url", image_url=dict(url=image(rgb))))
        task = "Name the image color in one English word." if rgb else "Reply only with "+word
    else:
        first,second = rgb
        content = [dict(type="text",text="Pair test "+nonce),
                   dict(type="image_url",image_url=dict(url=image(first))),
                   dict(type="text",text="Ignore padding:"+" x"*1800),
                   dict(type="image_url",image_url=dict(url=image(second)))]
        task = "Name only the SECOND image color in one English word."
    content.append(dict(type="text", text="Ignore padding:"+" x"*5000+"\n"+task))
    return content


def check(rows, reference=None, multi=False):
    cases = CASES + (MULTI if multi else [])
    if len(rows) != len(cases) or (reference is not None and len(reference) != len(rows)):
        raise ValueError("incomplete run")
    for i, (row, (word, _)) in enumerate(zip(rows, cases)):
        n, hit = row["n"], row["cached"]
        if n <= 4096 or row["answer"].lower().strip().rstrip(".!") != word or not row["ids"] or row["finish"] != "stop":
            raise ValueError(f"case {i}: invalid answer, token IDs or prompt length")
        if reference is None:
            if hit not in (None, 0):
                raise ValueError("reference had a cache hit")
            continue
        if any(row[k] != reference[i][k] for k in ("ids","n","answer","finish")):
            raise ValueError(f"case {i}: output or length differs from reference")
        if type(hit) is not int or not 0 <= hit <= n:
            raise ValueError(f"case {i}: missing or invalid cache counters")
        if i in (1,3,4,6,9,12) and hit < 4096:
            raise ValueError(f"case {i}: long repeated prefix not reused")
        if i == 10 and not 640 <= hit < 4096:
            raise ValueError("changed second image must reuse only the shared prefix")
        if i in (0,2,5,8,11) and hit >= 4096:
            raise ValueError(f"case {i}: unexpected long hit on new input")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--multi", action="store_true", help="also require two-image support")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--save-reference", type=Path)
    g.add_argument("--compare", type=Path)
    a = p.parse_args()
    ref = json.loads(a.compare.read_text()) if a.compare else None
    if a.compare:
        if ref.get("multi",False) != a.multi:
            raise ValueError("different image suite")
        check(ref["rows"], multi=a.multi)
        if ref["model"] != a.model:
            raise ValueError("different model")
    nonce = ref["nonce"] if a.compare else secrets.token_hex(12)
    rows = []
    for i,(word, rgb) in enumerate(CASES + (MULTI if a.multi else [])):
        content = content_for(i, word, rgb, nonce)
        payload = dict(model=a.model, messages=[dict(role="user",content=content)],
                       temperature=0, max_tokens=512, return_token_ids=True, include_reasoning=True)
        request = urllib.request.Request(a.base.rstrip("/")+"/chat/completions",
            data=json.dumps(payload).encode(), headers={"Content-Type":"application/json",
                "Authorization":"Bearer "+os.environ["VLLM_API_KEY"]})
        with urllib.request.urlopen(request, timeout=300) as response:
            obj = json.load(response)
        c, usage = obj["choices"][0], obj["usage"]
        rows.append(dict(n=usage["prompt_tokens"], ids=c.get("token_ids"),
                         answer=c["message"]["content"] or "", finish=c["finish_reason"],
                         cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")))
        print(word, rows[-1]["n"], rows[-1]["cached"], flush=True)
    check(rows, ref["rows"] if a.compare else None, multi=a.multi)
    if a.save_reference:
        with a.save_reference.open("x") as out:
            json.dump(dict(model=a.model, nonce=nonce, rows=rows, multi=a.multi), out)
        print("REFERENCE_SAVED")
    else:
        print("PASS_PREFIX_OUTPUT_IDS_AND_HITS")


if __name__ == "__main__":
    main()
