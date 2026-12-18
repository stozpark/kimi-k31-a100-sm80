"""Replay long visual prompts or growing coding conversations on fresh servers."""
import argparse
import json
import os
from pathlib import Path
import secrets
from time import perf_counter
from urllib.request import Request, urlopen

from bench_multi_seq import stream
from smoke_image_stock import image


def workloads(kind, nonce):
    if kind == "paired":
        for size in (131072, 262144):
            for mode in ("text", "image"):
                parts = [dict(type="text", text=f"Ignore label {nonce}-{size}-{mode}.")]
                if mode == "image":
                    parts.append(dict(type="image_url", image_url=dict(url=image((255,0,0)))))
                    task = "Name the image color in one English word."
                else:
                    task = "Reply only with red."
                parts.append(dict(type="text",text="Ignore padding:"+" x"*size+"\n"+task))
                yield f"{size}/{mode}", [dict(role="user",content=parts)], "red", size, False
    elif kind == "image":
        for size in (131072, 262144):
            for phase, word, rgb in (("cold","red",(255,0,0)), ("repeat","red",(255,0,0)),
                                     ("changed","blue",(0,0,255)), ("changed_repeat","blue",(0,0,255))):
                parts = [dict(type="text", text=f"Ignore label {nonce}-{size}."),
                         dict(type="image_url", image_url=dict(url=image(rgb))),
                         dict(type="text", text="Ignore padding:"+" x"*size+
                              "\nName the image color in one English word.")]
                yield f"{size}/{phase}", [dict(role="user",content=parts)], word, size, phase.endswith("repeat")
    elif kind == "soak":
        code = "".join(f"def f{i}(x): return x + {i}\n" for i in range(1024))
        history = [dict(role="system",content=f"Session {nonce}. Reply with only the integer result.")]
        for i in range(64):
            index = (i*137+19)%1024
            answer = str(index+i)
            history.append(dict(role="user",content=(code if i==0 else "")+f"What is f{index}({i})?"))
            yield f"turn/{i}", list(history), answer, 4096, i>0
            history.append(dict(role="assistant",content=answer))
    else:
        code = "".join(f"def f{i}(x): return x + {i}\n" for i in range(1024))
        history = [dict(role="system",content=f"Session {nonce}. Reply with only the integer result."),
                   dict(role="user",content=code+"\nWhat is f19(3)?")]
        for i, answer in enumerate(("22","24","25","50")):
            yield f"turn/{i}", list(history), answer, 4096, i > 0
            if i < 3:
                history.extend([dict(role="assistant",content=answer),
                                dict(role="user",content=("What is f22(2)?", "What is f24(1)?",
                                     "What is f25(f24(1))?")[i])])


def request(args, messages):
    body = dict(model=args.model, messages=messages, temperature=0, max_tokens=512,
                return_token_ids=True, include_reasoning=True, stream=True,
                stream_options=dict(include_usage=True))
    req = Request(args.base.rstrip("/")+"/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json",
                           "Authorization":"Bearer "+os.environ["VLLM_API_KEY"]})
    start = perf_counter()
    with urlopen(req, timeout=900) as response:
        row = stream(response)
    first, last = row.pop("first"), row.pop("last")
    row.update(ttft_ms=1000*(first-start), wall_s=perf_counter()-start,
               tpot_ms=1000*(last-first)/(len(row["ids"])-1) if last > first else None)
    return row


def check(row, answer, size, warm, prefix):
    n, hit = row["n"], row["cached"]
    if n < size * .95 or (size > 4096 and n > size * 1.05):
        raise ValueError(f"unexpected prompt size {n}")
    if row["finish"] != "stop" or row["answer"].lower().strip().rstrip(".!") != answer:
        raise ValueError("wrong response or truncation")
    if prefix:
        if type(hit) is not int or not 0 <= hit <= n:
            raise ValueError("invalid cache counter")
        if (warm and hit < max(4096, n*.9)) or (not warm and hit >= 4096):
            raise ValueError(f"unexpected prefix reuse {hit}/{n}")
    elif hit not in (None, 0):
        raise ValueError("reference cache hit")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["image","coding","paired","soak"])
    p.add_argument("--base", required=True)
    p.add_argument("--model", default="kimi-k31")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.out.exists() or a.repeats < 1 or (a.prefix and not a.reference):
        p.error("use a fresh output, positive repeats and a prefix-off reference for --prefix")
    ref = json.loads(a.reference.read_text()) if a.reference else None
    meta = dict(kind=a.kind, model=a.model, repeats=a.repeats)
    if ref is not None and (ref["prefix"] or any(ref[k]!=v for k,v in meta.items())):
        p.error("incompatible reference")
    nonce = ref["nonce"] if ref is not None else secrets.token_hex(12)
    rows = {}
    differences = 0
    for j in range(a.repeats):
        for name, messages, answer, size, warm in workloads(a.kind, f"{nonce}-{j}"):
            key = f"{j}/{name}"
            print("START",key,flush=True)
            row = request(a, messages)
            check(row, answer, size, warm, a.prefix)
            if a.kind=="paired" and name.endswith("/image"):
                text = rows[key.rsplit("/",1)[0]+"/text"]
                if abs(text["n"]-row["n"])>size*.01:
                    raise ValueError("paired prompts differ by more than 1%")
                row["image_over_text"] = row["ttft_ms"]/text["ttft_ms"]
            if ref is not None:
                base = ref["rows"][key]
                if base["n"] != row["n"]:
                    raise ValueError("prompt length changed")
                row["ttft_ratio"] = row["ttft_ms"]/base["ttft_ms"]
                row["id_diff"] = base["ids"] != row["ids"]
                differences += row["id_diff"]
            if a.kind == "image" and warm:
                original = key.rsplit("/",1)[0]+("/changed" if name.endswith("changed_repeat") else "/cold")
                row["repeat_id_diff"] = row["ids"] != rows[original]["ids"]
                differences += row["repeat_id_diff"]
            rows[key] = row
            print(key, json.dumps({k:v for k,v in row.items() if k != "ids"}), flush=True)
    with a.out.open("x") as f:
        json.dump(dict(meta, prefix=a.prefix, nonce=nonce, rows=rows), f)
    if differences:
        raise SystemExit("STRICT_IDS_INCONCLUSIVE")


if __name__ == "__main__":
    main()
