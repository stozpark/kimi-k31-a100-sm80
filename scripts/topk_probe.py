#!/usr/bin/env python3
"""Serial, paired top-k diagnosis for a dedicated --topk-probe server."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request
import uuid


def request(args, ids):
    body = dict(model=args.model, prompt=ids, max_tokens=args.position,
                temperature=0, seed=1234, logprobs=5, add_special_tokens=False,
                return_tokens_as_token_ids=True, stream=False)
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    req = urllib.request.Request(args.url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=args.timeout) as res:
        response = json.load(res)
    if response["usage"]["prompt_tokens"] != len(ids):
        raise ValueError("prompt length changed")
    lp = response["choices"][0]["logprobs"]
    if len(lp["tokens"]) != args.position or len(lp["top_logprobs"]) != args.position:
        raise ValueError("early EOS or missing logprobs; choose an earlier position")
    if not all(t.startswith("token_id:") for t in lp["tokens"]):
        raise ValueError("need return_tokens_as_token_ids support")
    for row in lp["top_logprobs"]:
        if not row or not all(t.startswith("token_id:") and math.isfinite(x)
                              for t, x in row.items()):
            raise ValueError("invalid top logprobs")
    return dict(tokens=lp["tokens"], top=lp["top_logprobs"])


def run_one(a, ids, mode):
    root = a.root
    token = uuid.uuid4().hex
    tmp = root / (token + ".tmp")
    tmp.write_text(token + " " + mode)
    tmp.replace(root / "active")
    try:
        result = request(a, ids)
        paths = [root / f"{token}.{i}.json" for i in range(a.pp * 8)]
        deadline = time.monotonic() + 5
        while not all(p.exists() for p in paths) and time.monotonic() < deadline:
            time.sleep(.1)
        if not all(p.exists() for p in paths):
            raise RuntimeError("missing worker receipts: check shared mount, PP, and sparse "
                               "prefill coverage; try an actual 8K+ token prompt")
        samples = [json.loads(p.read_text()) for p in paths]
        for i, rec in enumerate(samples):
            if (rec["mode"] != mode or rec["rank"] != i or
                    rec["spec"] != (0 if mode == "F" else 4) or
                    rec["shard"] != (mode not in "AD") or rec["reuse"] != (mode in "CEF")):
                raise RuntimeError("wrong route: " + str(rec))
        return dict(result, mode=mode, trial=token, samples=samples)
    finally:
        (root / "active").unlink(missing_ok=True)


def compare(runs):
    """All comparisons end at the FIRST differing output (inclusive)."""
    if len(runs) < 2:
        return {"n": len(runs)}
    steps = list(zip(*(r["tokens"] for r in runs), strict=True))
    first = next((i+1 for i, ts in enumerate(steps) if len(set(ts)) > 1), None)
    end = first or len(steps)
    rows = [r["top"][end-1] for r in runs]
    pair = sorted(rows[0], key=rows[0].get, reverse=True)[:2]
    gap = None
    if len(pair) == 2 and all(set(pair) <= x.keys() for x in rows):
        gaps = [x[pair[0]] - x[pair[1]] for x in rows]
        gap = max(gaps) - min(gaps)
    same_set_diff_order = changed_sets = incomparable = published_diff = 0
    for group in zip(*(r["samples"] for r in runs), strict=True):
        if len({(s["layer"],s["width"],s["rows"],s["row"]) for s in group}) > 1:
            incomparable += 1
        elif len({s["multiset"] for s in group}) > 1:
            changed_sets += 1
        else:
            same_set_diff_order += int(len({s["ordered"] for s in group}) > 1)
            published_diff += int(len({s["published"] for s in group}) > 1)
    return dict(n=len(runs), first_split=first, compared_position=end,
                pair=pair, gap_span_nat=gap, sampled_order_only=same_set_diff_order,
                sampled_published_diff_same_set=published_diff,
                sampled_changed_set=changed_sets, incomparable=incomparable)


def unstable(runs, threshold):
    result = compare(runs)
    return bool(result["first_split"] or (result["gap_span_nat"] or 0) >= threshold)


def schedule(a, take):
    if a.arms:
        for _ in range(a.repeats):
            for mode in a.arms:
                take(mode)
        return "explicit arms complete"
    # Spend nothing on E until C actually reproduces. Require a third E
    # before reporting apparent stabilization. At most 3 C and 3 E.
    threshold = a.gap_trigger
    c = [take("C"), take("C")]
    if not unstable(c, threshold):
        c.append(take("C"))
    if not unstable(c, threshold):
        return "C did not trigger in three runs; inconclusive"
    e = [take("E"), take("E")]
    if not unstable(e, threshold):
        e.append(take("E"))
    if unstable(e, threshold):
        return "E still varies; inspect gap reduction and compare AD"
    return "C triggered, E below trigger in three runs; suggestive only. Confirm with CE or AD"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True, help="flat JSON token IDs")
    p.add_argument("--model", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8422/v1/completions")
    p.add_argument("--position", type=int, default=15, help="1-based generated position")
    p.add_argument("--pp", type=int, choices=(3,4), default=4)
    p.add_argument("--gap-trigger", type=float, default=.02,
                   help="screening threshold in nats for fixed top-two gap range")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--arms", help="e.g. CE, AD, BC, ABCDE or F; default adaptive")
    p.add_argument("--repeats", type=int, default=2, help="explicit arms only")
    a = p.parse_args()
    if not math.isfinite(a.gap_trigger) or a.gap_trigger <= 0:
        p.error("gap trigger must be positive and finite")
    if a.position < 1 or a.repeats < 1 or (a.arms is not None and
            (not a.arms or (a.arms != "F" and not set(a.arms) <= set("ABCDE")))):
        p.error("positive counts required; F runs separately")
    ids = json.loads(a.ids.read_text())
    if not isinstance(ids, list) or len(ids) < 4096 or any(type(x) != int or x < 0 for x in ids):
        p.error("use at least 4096 actual token IDs")
    output = a.root / ("probe-" + uuid.uuid4().hex + ".jsonl")
    groups = {}
    with (a.root / "lock").open("a") as lock, output.open("x") as log:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (a.root / "active").exists():
            raise RuntimeError("active probe; check the previous process")
        print(output, flush=True)
        def take(mode):
            r = run_one(a, ids, mode)
            r.update(prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     position=a.position, model=a.model)
            log.write(json.dumps(r) + "\n")
            log.flush()
            groups.setdefault(mode, []).append(r)
            print(mode, json.dumps(compare(groups[mode])), flush=True)
            return r
        print(schedule(a, take))
        for x, y in ("CE","AD","BC","AC","DE"):
            if x in groups and y in groups:
                print(x+y, json.dumps(compare(groups[x]+groups[y])))


if __name__ == "__main__":
    main()
