"""Concurrent streamed image/text benchmark. Use separate fresh test servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
from statistics import median
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen

from smoke_multi_seq import CASES, image


def stream(lines):
    ids, answer, first, last, finish, usage = [], "", None, None, None, {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError("stream error")
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            tokens = choice.get("token_ids") or []
            if tokens:
                last = perf_counter()
                if first is None:
                    first = last
                ids.extend(tokens)
            answer += choice["delta"].get("content") or ""
            finish = choice.get("finish_reason") or finish
    else:
        raise ValueError("truncated stream")
    if not ids or len(ids) != usage.get("completion_tokens") or not finish:
        raise ValueError("missing streamed token IDs, usage or finish reason")
    return dict(ids=ids, answer=answer, finish=finish, n=usage["prompt_tokens"],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                first=first, last=last)


def wave(args, label, count, phase):
    barrier = Barrier(count, timeout=60)

    def send(i):
        word, rgb = CASES[i]
        if phase.startswith("changed") and rgb:
            word, rgb = CASES[(i+2) % len(CASES)]
        content = [dict(type="text", text=f"Ignore label {label}-{i}.")]
        if rgb:
            content.append(dict(type="image_url", image_url=dict(url=image(rgb))))
        task = "Name the image color in one English word." if rgb else "Reply only with "+word
        content.append(dict(type="text", text="Ignore padding:"+" x"*5000+"\n"+task))
        body = dict(model=args.model, messages=[dict(role="user", content=content)],
                    stream=True, stream_options=dict(include_usage=True), temperature=0,
                    max_tokens=512, return_token_ids=True, include_reasoning=True)
        req = Request(args.base.rstrip("/")+"/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type":"application/json",
                               "Authorization":"Bearer "+os.environ["VLLM_API_KEY"]})
        barrier.wait()
        start = perf_counter()
        with urlopen(req, timeout=600) as response:
            row = stream(response)
        first, last = row.pop("first"), row.pop("last")
        size = len(row["ids"])
        return dict(row, expected=word, image=bool(rgb), start=start, end=perf_counter(),
                    ttft_ms=1000*(first-start),
                    tpot_ms=1000*(last-first)/(size-1) if last > first else None)

    order = list(range(count))
    if phase.endswith("repeat"):
        order.reverse()
    with ThreadPoolExecutor(count) as pool:
        rows = dict(zip(order, pool.map(send, order)))
    return [rows[i] for i in range(count)]


def summarize(rows, phase, prefix, ref=None):
    if ref is not None and len(rows) != len(ref):
        raise ValueError("incomplete reference")
    correct = hits = changed = images = image_ok = 0
    for i, row in enumerate(rows):
        hit, n = row["cached"], row["n"]
        warm = phase.endswith("repeat") or (phase == "changed" and not row["image"])
        if n <= 4096 or not 0 < len(row["ids"]) <= 512:
            raise ValueError("invalid probe length")
        if prefix:
            if type(hit) is not int or not 0 <= hit <= n or (hit >= 4096) != warm:
                raise ValueError(f"{phase} request {i} unexpected cached_tokens={hit}")
        elif hit not in (None, 0):
            raise ValueError("cache hit in prefix-off run")
        hits += int((hit or 0) >= 4096)
        ok = row["finish"] == "stop" and row["answer"].strip().lower().rstrip(".!") == row["expected"]
        correct += ok
        images += row["image"]
        image_ok += ok and row["image"]
        if ref is not None:
            if any(row[k] != ref[i][k] for k in ("n","expected","image")):
                raise ValueError("input mismatch")
            changed += row["ids"] != ref[i]["ids"]
    elapsed = max(x["end"] for x in rows)-min(x["start"] for x in rows)
    tpot = [x["tpot_ms"] for x in rows if x["tpot_ms"] is not None]
    return dict(clients=len(rows), phase=phase, accuracy=correct/len(rows),
                image_accuracy=image_ok/images, long_hits=hits,
                id_differences=changed if ref is not None else None,
                ttft_ms=median(x["ttft_ms"] for x in rows),
                tpot_ms=median(tpot) if tpot else None, tpot_samples=len(tpot),
                total_tok_s=sum(len(x["ids"]) for x in rows)/elapsed)


def main():
    p = argparse.ArgumentParser()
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
    if ref is not None and (ref["model"] != a.model or ref["prefix"] or
                            ref["repeats"] != a.repeats or not ref["valid"]):
        p.error("incompatible reference")
    result = dict(run_id=secrets.token_hex(16), model=a.model, repeats=a.repeats, prefix=a.prefix, valid=True,
                  nonce=ref["nonce"] if ref is not None else secrets.token_hex(12), waves={})
    differences = 0
    for count in (1,2,4,8):
        for j in range(a.repeats):
            label = f"{result['nonce']}-{count}-{j}"
            for phase in ("cold","repeat","changed","changed_repeat"):
                key = f"{count}/{j}/{phase}"
                rows = wave(a, label, count, phase)
                previous = ref["waves"][key] if ref is not None else None
                stats = summarize(rows, phase, a.prefix, previous and previous["rows"])
                if previous:
                    for k in ("ttft_ms","tpot_ms","total_tok_s"):
                        base = previous["stats"][k]
                        stats[k+"_ratio"] = stats[k]/base if base and stats[k] is not None else None
                if phase.endswith("repeat"):
                    original = "cold" if phase == "repeat" else "changed"
                    prior = result["waves"][f"{count}/{j}/{original}"]["rows"]
                    stats["repeat_id_differences"] = sum(x["ids"] != y["ids"] for x,y in zip(rows,prior))
                differences += (stats["id_differences"] or 0) + stats.get("repeat_id_differences",0)
                result["valid"] &= stats["accuracy"] == 1
                result["waves"][key] = dict(rows=rows, stats=stats)
                print(key, json.dumps(stats), flush=True)
    with a.out.open("x") as f:
        json.dump(result, f)
    if not result["valid"]:
        raise SystemExit("FAIL_ANSWERS")
    if differences:
        raise SystemExit("STRICT_IDS_INCONCLUSIVE")
    print("MATCH_SAMPLED_IDS" if ref is not None else "REFERENCE_SAVED")


if __name__ == "__main__":
    main()
