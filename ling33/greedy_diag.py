"""Serial, loopback-only A/A qualification for an already running Ling server."""
import argparse
import hashlib
import itertools
import json
import os
import re
import statistics
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import bench

if not hasattr(__loader__, "archive"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from decode_delta import first_difference, ids_ok, parse_completion
from stock_delta import digest

TEXT = "Observe the blue sky over the river. "
QUESTIONS = {
    "korean": "서울과 부산의 기후 차이를 한국어로 두 문장으로 설명해 주세요.",
    "code": "Write a Python function that returns the second largest distinct integer in a list.",
    "math": "한 개에 350원인 사과 17개를 사고 10,000원을 냈다. 거스름돈은 얼마인가?",
}
LENGTHS = (512, 2047, 2048, 2049, 2052, 4096, 7680)


def api(route, **fields):
    req = bench.post(route, **fields)
    if route == "detokenize":
        req = Request(req.full_url, json.dumps(dict(model="ling33", **fields)).encode(),
                      {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=900) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{route}: HTTP {exc.code}: {exc.read(512)!r}") from exc


@lru_cache(maxsize=512)
def label(token):
    try:
        return api("detokenize", tokens=[token])["prompt"]
    except (RuntimeError, URLError, TimeoutError, KeyError, ValueError):
        return None


def sample(ids, limit, mode, fixed):
    if mode == "stream":
        return bench.measure(ids, limit, 900, keep_ids=True)
    options = dict(logprobs=10, return_tokens_as_token_ids=True) if mode == "lp" else {}
    body = api("v1/completions", prompt=ids, stream=False, temperature=0,
               max_tokens=limit, ignore_eos=fixed, return_token_ids=True, **options)
    if mode == "lp":
        row = parse_completion(body, ids, limit)
    else:
        c, = body["choices"]
        seq = c["token_ids"]
        if (c["prompt_token_ids"] != ids or not ids_ok(seq) or len(seq) != limit
                or body["usage"]["completion_tokens"] != limit
                or body["usage"]["prompt_tokens"] != len(ids)):
            raise ValueError("bad plain completion IDs or usage")
        row = dict(ids=seq, finish=c["finish_reason"], response_id=body["id"])
    if fixed and row["finish"] != "length":
        raise ValueError("truncated fixed-length completion")
    row["text"] = body["choices"][0]["text"]
    row["output_sha256"] = hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest()
    return row


def compare(a, b):
    diff = first_difference(a, b)
    if not diff or diff["kind"] != "token":
        return diff
    i = diff["position"]
    ranks = []
    for side, row in (("left", a), ("right", b)):
        diff[side + "_text"] = label(row["ids"][i])
        if "steps" in row:
            scores = row["steps"][i]["logprobs"]
            order = sorted(scores, key=lambda k: (-scores[k], int(k)))[:10]
            ranks.append(order)
            diff[side + "_top10"] = [[int(k), scores[k]] for k in order]
            diff[side + "_margin_nat"] = scores[order[0]] - scores[order[1]]
    if len(ranks) == 2:
        x, y = ranks
        diff["top10_overlap"] = len(set(x) & set(y))
        diff["rank_pairs"] = {k: [r.index(k)+1 if k in r else None for r in ranks]
                              for k in sorted(set(x) | set(y), key=int)}
    return diff


def summarize(rows):
    pairs = []
    for (i, a), (j, b) in itertools.combinations(enumerate(rows, 1), 2):
        pairs.append(dict(trials=[i, j], difference=compare(a, b)))
    diffs = [p["difference"] for p in pairs if p["difference"]]
    summary = dict(trials=len(rows), pairs=len(pairs), unique_ids=len({tuple(r["ids"]) for r in rows}),
                   first_token_agree=len(pairs) - sum(d["position"] == 0 for d in diffs),
                   sequence_agree=len(pairs)-len(diffs),
                   first_diff_0based=dict(Counter(d["position"] for d in diffs)))
    if "decode_tps" in rows[0]:
        for k in ("ttft_ms", "tpot_ms", "decode_tps"):
            summary[k] = round(statistics.median(r[k] for r in rows), 3)
    return summary, pairs


def groups(plan):
    unit = api("tokenize", prompt=TEXT)["tokens"]
    if not ids_ok(unit) or not unit:
        raise ValueError("invalid tokenizer response")

    def repeated(n):
        return (unit * (n // len(unit)+1))[:n]

    if plan in ("core", "all"):
        for mode, count in (("stream", 5), ("plain", 5), ("lp", 10)):
            yield "baseline", repeated(7680), 128, mode, count, True
    if plan in ("speed", "all", "sweep"):
        for n in LENGTHS:
            for mode in (("stream",) if plan == "speed" else ("stream", "lp")):
                yield f"p{n}", repeated(n), 64, mode, 5, True
    if plan in ("all", "sweep"):
        for name, text in QUESTIONS.items():
            ids = api("tokenize", prompt=text)["tokens"]
            yield name, ids, 128, "lp", 5, False


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def scan_log(path):
    patterns = {
        "csa_requested": "Ling SM80 CSA prefill requested=",
        "csa_active": "Ling SM80 CSA active",
        "moe_or_marlin": r"Marlin|expert.parallel|moe.backend",
        "custom_ar": r"custom.all.reduce|custom_ar_allowed",
        "preemption_or_recompute": r"preempt|recomput",
        "nan_or_cuda_warning": r"\bnan\b|CUDA.*(warn|error)|(warn|error).*CUDA",
    }
    compiled = {key: re.compile(value, re.I) for key, value in patterns.items()}
    hits = {key: [] for key in patterns}
    with path.open(errors="replace") as f:
        for number, line in enumerate(f, 1):
            for key, pattern in compiled.items():
                if pattern.search(line):
                    hits[key].append(number)
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", choices=["core", "speed", "sweep", "all"], default="core")
    p.add_argument("--server-log", type=Path, help="Optional local log, report matching line numbers")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "run.json", dict(plan=a.plan, port=int(os.getenv("LING_PORT", "8200")),
                                 model="ling33", temperature=0, synthetic=TEXT, questions=QUESTIONS))
    if a.server_log:
        save(a.out / "log-lines-before.json", scan_log(a.server_log))
    report = {}
    for name, ids, limit, mode, count, fixed in groups(a.plan):
        if not ids_ok(ids) or not ids or len(ids)+limit > 8192:
            raise ValueError("invalid smoke prompt")
        key = name + "-" + mode
        print(key, len(ids), "input tokens", flush=True)
        dest = a.out / key
        dest.mkdir()
        save(dest / "input.json", dict(ids=ids, prompt_sha256=digest(ids), max_tokens=limit,
                                      ignore_eos=fixed, mode=mode))
        rows = []
        if mode == "stream":
            save(dest / "warmup.json", sample(ids, limit, mode, fixed))
        for trial in range(1, count+1):
            row = sample(ids, limit, mode, fixed)
            save(dest / f"trial-{trial:02d}.json", row)
            rows.append(row)
            print(key, trial, row["output_sha256"][:12], flush=True)
        report[key], pairs = summarize(rows)
        save(dest / "pairs.json", pairs)
        save(a.out / "summary.json", report)
        print(key, report[key], flush=True)


    if a.server_log:
        save(a.out / "log-lines-after.json", scan_log(a.server_log))


if __name__ == "__main__":
    main()
