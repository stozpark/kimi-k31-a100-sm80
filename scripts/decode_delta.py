#!/usr/bin/env python3
"""Continuous greedy decode screen; only compare identical token histories."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import urllib.request

from stock_delta import digest, parse_step, screen_samples, validate_scores
from decode_trace import annotate, join

SCHEMA = 2
EXIT = {"NO_EXCESS_OBSERVED": 0, "EXCEEDS_OBSERVED_AA": 1, "INCONCLUSIVE": 2}


def ids_ok(ids):
    return isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)


def status(values):
    values = set(values)
    return ("EXCEEDS_OBSERVED_AA" if "EXCEEDS_OBSERVED_AA" in values else
            "INCONCLUSIVE" if "INCONCLUSIVE" in values else "NO_EXCESS_OBSERVED")


def parse_steps(tokens, values, tops, ids):
    if not ids_ok(ids) or not ids or not all(isinstance(x, list) and len(x) == len(ids)
                                              for x in (tokens, values, tops)):
        raise ValueError("missing/misaligned token logprobs")
    steps = []
    for i, (t, value, top) in enumerate(zip(tokens, values, tops)):
        selected, scores = parse_step(t, value, top)
        if int(selected) != ids[i]:
            raise ValueError("logprob token ID does not match emitted ID")
        steps.append(dict(selected=selected, logprobs=scores))
    return steps


def chat_steps(content, ids):
    if not isinstance(content, list):
        raise ValueError("missing chat logprob content")
    tops = []
    for item in content:
        top = {x["token"]: x["logprob"] for x in item["top_logprobs"]}
        if len(top) != len(item["top_logprobs"]):
            raise ValueError("duplicate chat top-logprob token")
        tops.append(top)
    return parse_steps([x["token"] for x in content],
                       [x["logprob"] for x in content], tops, ids)


def parse_completion(body, prompt, limit):
    choices = body["choices"]
    usage = body["usage"]
    if len(choices) != 1 or usage["prompt_tokens"] != len(prompt):
        raise ValueError("unexpected prompt count or number of choices")
    c = choices[0]
    ids = c["token_ids"]
    if c["prompt_token_ids"] != prompt or not ids_ok(ids) or len(ids) != usage["completion_tokens"]:
        raise ValueError("returned prompt/output IDs mismatch")
    lp = c["logprobs"]
    row = dict(ids=ids, steps=parse_steps(lp["tokens"], lp["token_logprobs"], lp["top_logprobs"], ids),
               finish=c["finish_reason"], n=len(prompt), prompt_sha256=digest(prompt),
               cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               response_id=body["id"], metrics=body.get("metrics"))
    validate_row(row, limit)
    return row


def validate_row(row, limit):
    ids, steps = row["ids"], row["steps"]
    if not ids_ok(ids) or not 0 < len(ids) <= limit or len(steps) != len(ids):
        raise ValueError("invalid emitted sequence length")
    if row["finish"] not in ("stop", "length") or (row["finish"] == "length" and len(ids) != limit):
        raise ValueError("unexpected or truncated finish")
    for t, step in zip(ids, steps):
        if step["selected"] != str(t):
            raise ValueError("misaligned selected token")
        validate_scores(step["selected"], step["logprobs"])
    n, cached = row["n"], row["cached"]
    if type(n) is not int or n <= 0 or (cached is not None and
            (type(cached) is not int or not 0 <= cached <= n)):
        raise ValueError("invalid cache/prompt token count")
    if not isinstance(row["prompt_sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",row["prompt_sha256"]):
        raise ValueError("invalid rendered prompt hash")
    if not isinstance(row["response_id"], str) or not row["response_id"]:
        raise ValueError("missing response identity")


def check_cache(row, mode, phase, minimum):
    hit = row["cached"]
    if mode == "off":
        if hit not in (None, 0):
            raise ValueError("unexpected prefix hit in cache-off control")
        return
    if hit is None or (phase == "warm" and hit < minimum) or (phase == "cold" and hit != 0):
        raise ValueError("missing/unexpected cached-token coverage")


def collect(a):
    cases = json.loads(Path(a.cases).read_text())
    if not isinstance(cases, list) or not cases or a.repeats < 2 or not 2 <= a.logprobs <= 20 or a.max_tokens < 2:
        raise ValueError("need cases, >=2 repeats, 2..20 logprobs, max_tokens>=2")
    manifest = {}
    for c in cases:
        name, ids = c["id"], c["ids"]
        if not isinstance(name, str) or not name or name in manifest or not ids_ok(ids) or not ids:
            raise ValueError("invalid/duplicate case")
        manifest[name] = dict(sha=digest(ids), n=len(ids))
    phases = ["cold", "warm"] if a.paired_cache else ["single"]
    if a.cache == "on" and not a.allow_prefix_reset:
        raise ValueError("cache-on requires --allow-prefix-reset on an idle private dev pool")
    if a.cache == "on" and (not a.paired_cache or not all(v["n"] > a.min_cached for v in manifest.values())):
        raise ValueError("cache-on needs paired-cache and prompts longer than min-cached")
    # Cold means first request for each exact prefix in a freshly started pool.
    # With repeated trials use explicit per-case/rerun salt only via different
    # fixed token lists. Reset prefix cache before each paired cold/warm cycle.
    params = dict(model=a.model, temperature=0, max_tokens=a.max_tokens, n=1, seed=a.seed,
                  logprobs=a.logprobs, add_special_tokens=False,
                  return_tokens_as_token_ids=True, return_token_ids=True,
                  ignore_eos=a.ignore_eos, stream=False, top_p=1., top_k=-1, min_p=0.,
                  repetition_penalty=1., presence_penalty=0., frequency_penalty=0., min_tokens=0)
    matrix = dict(cases=manifest, repeats=a.repeats, phases=phases, min_cached=a.min_cached)
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    def post(path, data):
        req = urllib.request.Request(a.url.rstrip("/") + path, data=json.dumps(data).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=a.timeout) as resp:
            return json.load(resp)
    with Path(a.output).open("x") as out:
        for trial in range(a.repeats):
            ordered = cases.copy()
            random.Random(a.seed + trial).shuffle(ordered)
            for case in ordered:
                if a.paired_cache and a.cache == "on":
                    # Dev-only endpoint; fail closed if not enabled. Never reset a production cache.
                    if post("/reset_prefix_cache", {}).get("success") is not True:
                        raise ValueError("prefix cache reset failed; wait until idle and start a new capture")
                for phase in phases:
                    request_id = "decode-" + digest([a.run_id, case["id"], trial, phase])[:24]
                    body = post("/v1/completions", dict(params, prompt=case["ids"], request_id=request_id))
                    row = parse_completion(body, case["ids"], a.max_tokens)
                    if request_id not in row["response_id"]:
                        raise ValueError("response did not preserve explicit request identity")
                    check_cache(row, a.cache, phase, a.min_cached)
                    row.update(schema=SCHEMA, arm=a.arm, run_id=a.run_id, control_id=a.control_id,
                               case=case["id"], trial=trial, phase=phase, matrix=matrix,
                               params=params, cache=a.cache, spec=a.spec, graph=a.graph)
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                    out.flush()


def load(path, arm):
    rows, meta, seen_ids = {}, None, set()
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["schema"] != SCHEMA or r["arm"] != arm:
            raise ValueError("schema/arm mismatch")
        m = {k:r[k] for k in ("control_id", "run_id", "matrix", "params", "cache", "spec","graph")}
        if meta is not None and m != meta:
            raise ValueError("mixed capture metadata")
        meta = m
        matrix, p = m["matrix"], m["params"]
        if (not all(isinstance(m[k], str) and m[k] for k in ("control_id","run_id")) or
            type(matrix["repeats"]) is not int or matrix["repeats"] < 2 or not matrix["cases"] or
            matrix["phases"] not in (["single"], ["cold","warm"]) or
            type(matrix["min_cached"]) is not int or matrix["min_cached"] < 1 or
            m["cache"] not in ("on","off") or m["graph"] not in ("eager","decode") or type(m["spec"]) is not int or not 0 <= m["spec"] <= 7 or
            (m["cache"] == "on" and matrix["phases"] != ["cold","warm"]) or
            p["temperature"] != 0 or p["n"] != 1 or p["stream"] is not False or
            type(p["seed"]) is not int or not isinstance(p["model"],str) or not p["model"] or
            p["add_special_tokens"] is not False or p["return_tokens_as_token_ids"] is not True or
            p["return_token_ids"] is not True or type(p["max_tokens"]) is not int or p["max_tokens"] < 2 or
            type(p["ignore_eos"]) is not bool or any(p.get(k)!=v for k,v in dict(top_p=1.,top_k=-1,min_p=0.,repetition_penalty=1.,presence_penalty=0.,frequency_penalty=0.,min_tokens=0).items()) or type(p["logprobs"]) is not int or not 2 <= p["logprobs"] <= 20):
            raise ValueError("invalid capture metadata")
        validate_row(r, p["max_tokens"])
        check_cache(r, m["cache"], r["phase"], matrix["min_cached"])
        if matrix["cases"][r["case"]] != dict(sha=r["prompt_sha256"], n=r["n"]):
            raise ValueError("prompt identity mismatch")
        k = (r["case"], r["phase"], r["trial"])
        if type(r["trial"]) is not int or k in rows or r["response_id"] in seen_ids:
            raise ValueError("duplicate/invalid trial or request ID")
        seen_ids.add(r["response_id"])
        rows[k] = r
    if not rows:
        raise ValueError("empty capture")
    expected = set(itertools.product(meta["matrix"]["cases"], meta["matrix"]["phases"],
                                     range(meta["matrix"]["repeats"])))
    if set(rows) != expected:
        raise ValueError("incomplete capture matrix")
    return meta, rows


def first_difference(a, b):
    x, y = a["ids"], b["ids"]
    i = next((i for i, (u,v) in enumerate(zip(x,y)) if u != v), min(len(x),len(y)))
    if i == len(x) == len(y) and a["finish"] == b["finish"]:
        return None
    result = dict(position=i, history_sha256=digest(x[:i]), history_length=i,
                  left_id=x[i] if i < len(x) else None, right_id=y[i] if i < len(y) else None,
                  left_response_id=a.get("response_id"), right_response_id=b.get("response_id"),
                  left_cached=a.get("cached"), right_cached=b.get("cached"),
                  left_finish=a["finish"], right_finish=b["finish"])
    if i >= min(len(x),len(y)):
        return dict(result, kind="finish" if x==y else "length", logprob_status="NO_TWO_TOKEN_SCORES")
    if "steps" not in a or "steps" not in b:
        return dict(result, kind="token", logprob_status="MISSING_LOGPROBS")
    u, v = map(str, (x[i],y[i]))
    xs, ys = a["steps"][i]["logprobs"], b["steps"][i]["logprobs"]
    both = all(k in xs and k in ys for k in (u,v))
    return dict(result, kind="token", logprob_status="MEASURED" if both else "MISSING_ANCHOR",
                left_scores={k:xs.get(k) for k in (u,v)}, right_scores={k:ys.get(k) for k in (u,v)},
                gap_delta_nat=abs((xs[u]-xs[v])-(ys[u]-ys[v])) if both else None)


def sequence_pairs(pairs):
    diffs, total = [], 0
    for a,b in pairs:
        total += 1
        result = first_difference(a,b)
        if result:
            diffs.append(result)
    return dict(pairs=total, mismatches=len(diffs), rate=len(diffs)/total if total else None,
                first_differences=diffs)


def compare_sequences(a, b, min_repeats, margin_nat, rate_margin):
    """Group by exact generated history (prompt identity checked by caller)."""
    histories = [{},{}]
    for side, rows in enumerate((a,b)):
        for row in rows:
            for i, step in enumerate(row["steps"]):
                history = tuple(row["ids"][:i])
                histories[side].setdefault(history, []).append(step)
    aa = sequence_pairs(itertools.combinations(a,2))
    ab = sequence_pairs(itertools.product(a,b))
    bb = sequence_pairs(itertools.combinations(b,2))
    measurements, skipped = [], [0,0]
    for h in sorted(histories[0].keys() | histories[1].keys()):
        x,y = (m.get(h,[]) for m in histories)
        if not x or not y:
            skipped[int(bool(y))] += 1
            continue
        measurements.append(dict(screen_samples(x,y,min_repeats,margin_nat,rate_margin),
                                 position=len(h), history_sha256=digest(h)))
    results = [m["status"] for m in measurements]
    # One-sided histories are intentionally not compared; a length-only
    # mismatch has no second token distribution to score.
    if any(skipped) or any(d["logprob_status"] != "MEASURED"
                           for r in (aa,ab,bb) for d in r["first_differences"]):
        results.append("INCONCLUSIVE")
    if aa["rate"] is not None and any(r["rate"] is not None and r["rate"] > aa["rate"]+rate_margin+1e-12 for r in (ab,bb)):
        results.append("EXCEEDS_OBSERVED_AA")
    if min(max(len(r["ids"]) for r in a), max(len(r["ids"]) for r in b)) < 2:
        results.append("INCONCLUSIVE")
    return dict(status=status(results), stock_aa=aa, stock_candidate_ab=ab, candidate_bb=bb,
                common_histories=measurements, unmatched_stock_histories=skipped[0],
                unmatched_candidate_histories=skipped[1])


def compare(stock, candidate, min_repeats=5, margin_nat=0., rate_margin=0., stock_logs=(), candidate_logs=()):
    if min_repeats < 2 or not math.isfinite(margin_nat) or margin_nat < 0 or not 0 <= rate_margin <= 1:
        raise ValueError("invalid measurement margins")
    am,A = load(stock,"stock")
    bm,B = load(candidate,"candidate")
    if (am["run_id"] == bm["run_id"] or any(am[k] != bm[k] for k in ("control_id","params","matrix"))
            or set(A) != set(B)):
        raise ValueError("unmatched/duplicate runs")
    cases = {}
    for name,phase in itertools.product(am["matrix"]["cases"],am["matrix"]["phases"]):
        x,y = ([side[name,phase,j] for j in range(am["matrix"]["repeats"])] for side in (A,B))
        cases.setdefault(name,{})[phase] = dict(
            compare_sequences(x,y,min_repeats,margin_nat,rate_margin),
            cached_stock=[r["cached"] for r in x], cached_candidate=[r["cached"] for r in y])
    if {r["response_id"] for r in A.values()} & {r["response_id"] for r in B.values()}:
        raise ValueError("overlapping request identity across arms")
    traces = [join(rows.values(),logs,meta["spec"],meta["cache"],meta["graph"])
              for rows,logs,meta in ((A,stock_logs,am),(B,candidate_logs,bm))]
    report = dict(status=status(v["status"] for c in cases.values() for v in c.values()),
                  stock=am,candidate=bm,cases=cases, deployment_gate="NOT_EVALUATED",
                  runtime_stock=traces[0],runtime_candidate=traces[1])
    annotate(report,traces)
    return report


def replay_cases(stock,candidate,cases_path,output):
    """Build fixed-prefix prefill probes at AB first differences (not runtime replay)."""
    am,A = load(stock,"stock")
    bm,B = load(candidate,"candidate")
    if am["run_id"] == bm["run_id"] or any(am[k]!=bm[k] for k in ("control_id","params","matrix")):
        raise ValueError("unmatched replay captures")
    source = json.loads(Path(cases_path).read_text())
    prompts = {c["id"]:c["ids"] for c in source}
    if len(prompts)!=len(source) or {k:dict(sha=digest(v),n=len(v)) for k,v in prompts.items()}!=am["matrix"]["cases"]:
        raise ValueError("replay source prompts do not match captures")
    probes = {}
    for name,phase in itertools.product(prompts,am["matrix"]["phases"]):
        x,y = ([r for (c,p,_),r in side.items() if (c,p)==(name,phase)] for side in (A,B))
        for a,b in itertools.product(x,y):
            d = first_difference(a,b)
            if d and d["kind"] == "token":
                ids = prompts[name] + a["ids"][:d["position"]]
                k = digest(ids)
                probes.setdefault(k,dict(id="first-"+k,ids=ids,source_case=name,position=d["position"]))
    with Path(output).open("x") as out:
        json.dump(list(probes.values()),out,allow_nan=False)
    return len(probes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd",required=True)
    c = sub.add_parser("collect")
    for k in ("url","model","cases","control-id","run-id","output"):
        c.add_argument("--"+k,required=True)
    c.add_argument("--arm",choices=("stock","candidate"),required=True)
    c.add_argument("--cache",choices=("off","on"),required=True)
    c.add_argument("--spec",type=int,choices=range(8),required=True,help="declared server spec width")
    c.add_argument("--graph",choices=("eager","decode"),required=True,help="declared server graph mode")
    c.add_argument("--repeats",type=int,default=5)
    c.add_argument("--logprobs",type=int,default=20)
    c.add_argument("--max-tokens",type=int,default=128)
    c.add_argument("--seed",type=int,default=2027)
    c.add_argument("--timeout",type=float,default=3600.)
    c.add_argument("--paired-cache",action="store_true",help="isolated dev pool only; reset before each cold-on trial")
    c.add_argument("--allow-prefix-reset",action="store_true",help="explicitly allow reset of idle isolated dev server")
    c.add_argument("--min-cached",type=int,default=4096)
    c.add_argument("--ignore-eos",action="store_true")
    d = sub.add_parser("compare")
    d.add_argument("--stock",required=True)
    d.add_argument("--candidate",required=True)
    d.add_argument("--min-repeats",type=int,default=5)
    d.add_argument("--margin-nat",type=float,default=0.)
    d.add_argument("--rate-margin",type=float,default=0.)
    d.add_argument("--stock-log",action="append",default=[])
    d.add_argument("--candidate-log",action="append",default=[])
    r = sub.add_parser("replay-cases",help="export exact prefixes for one-token prefill diagnosis")
    for k in ("stock","candidate","cases","output"):
        r.add_argument("--"+k,required=True)
    try:
        a = p.parse_args()
        if a.cmd == "replay-cases":
            count = replay_cases(a.stock,a.candidate,a.cases,a.output)
            print("fixed-prefix probes:",count)
            return 0 if count else 2
        if a.cmd == "collect":
            if a.min_cached < 1:
                raise ValueError("positive min-cached required")
            collect(a)
            return 0
        r = compare(a.stock,a.candidate,a.min_repeats,a.margin_nat,a.rate_margin,a.stock_log,a.candidate_log)
        print(json.dumps(r,indent=2,allow_nan=False))
        runtime = [r["runtime_stock"]["status"],r["runtime_candidate"]["status"]]
        if "FAIL" in runtime or r["status"] == "EXCEEDS_OBSERVED_AA":
            return 1
        if "INCONCLUSIVE" in runtime or "NOT_EVALUATED" in runtime:
            return 2
        return EXIT[r["status"]]
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("INVALID_OR_INCOMPLETE_CAPTURE:",exc,file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
