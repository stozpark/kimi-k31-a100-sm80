"""Single-stream Ling completion benchmark. Use a dedicated local server."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post(path, **fields):
    port = int(os.getenv("LING_PORT", "8200"))
    return Request(
        f"http://127.0.0.1:{port}/{path}",
        json.dumps(dict(model="ling33", add_special_tokens=False, **fields)).encode(),
        {"Content-Type": "application/json"},
    )


def measure(ids, output, timeout, *, keep_ids=False):
    req = post("v1/completions", prompt=ids, stream=True, temperature=0,
               max_tokens=output, ignore_eos=True, return_token_ids=True,
               stream_options={"include_usage": True})
    tokens = []
    first = last = usage = finish = None
    start = time.perf_counter()
    with urlopen(req, timeout=timeout) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                if choice.get("token_ids"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    tokens.extend(choice["token_ids"])
        else:
            raise RuntimeError("Incomplete SSE stream")
        end = time.perf_counter()
    if (not usage or usage["prompt_tokens"] != len(ids)
            or usage["completion_tokens"] != output or len(tokens) != output
            or finish != "length" or first is None or last <= first):
        raise RuntimeError(f"Check counts, timing and finish: {usage}, {len(tokens)}, {finish}")
    stats = dict(ttft_ms=1000*(first-start), e2e_s=end-start,
                tpot_ms=1000*(last-first)/(output-1),
                decode_tps=(output-1)/(last-first), input_per_ttft=len(ids)/(first-start),
                output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
    if keep_ids:
        stats.update(ids=tokens, finish=finish)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--prompt", type=int, default=24576)
    p.add_argument("--output", type=int, default=128)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--timeout", type=int, default=7200)
    a = p.parse_args()
    if min(a.prompt, a.output-1, a.repeat, a.timeout) < 1 or a.warmup < 0:
        p.error("Use positive lengths, output >= 2 and warmup >= 0")
    with urlopen(post("tokenize", prompt="Observe the blue sky over the river. "), timeout=60) as r:
        unit = json.load(r)["tokens"]
    ids = (unit * (a.prompt // len(unit) + 1))[:a.prompt]
    rows = []
    with a.csv.open("x", newline="") as f:
        for i in range(-a.warmup, a.repeat):
            result = measure(ids, a.output, a.timeout)
            print(i, result, flush=True)
            if i < 0:
                continue
            row = dict(trial=i+1, prompt=a.prompt, output=a.output, **result)
            if not rows:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
    for key in ("ttft_ms", "e2e_s", "tpot_ms", "decode_tps", "input_per_ttft"):
        values = sorted(row[key] for row in rows)
        print(key, "median", round(statistics.median(values), 3),
              "p95", round(values[math.ceil(.95*len(values))-1], 3))


if __name__ == "__main__":
    main()
