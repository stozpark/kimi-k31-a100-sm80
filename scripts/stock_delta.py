#!/usr/bin/env python3
"""Measure incremental next-token logprob drift on identical, fixed token prefixes.

No dependencies beyond Python. This is an empirical screen, not a model-quality
or statistical equivalence certificate. Full distributions are not exposed by
the API; missing anchor coverage is inconclusive, never treated as zero drift.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import pathlib
import random
import re
import statistics
import sys
import urllib.request

SCHEMA = 1
TOKEN = re.compile(r"token_id:(\d+)")


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def token_id(text):
    m = TOKEN.fullmatch(text)
    if not m:
        raise ValueError("API must return token_id:N, not decoded token strings")
    return str(int(m.group(1)))


def parse_response(body, n):
    choices = body["choices"]
    if len(choices) != 1 or body["usage"]["prompt_tokens"] != n or body["usage"]["completion_tokens"] != 1:
        raise ValueError("expected one generated token and exact prompt token count")
    lp = choices[0]["logprobs"]
    if not all(len(lp[key]) == 1 for key in ("tokens", "token_logprobs", "top_logprobs")):
        raise ValueError("expected next-token-only logprobs")
    return parse_step(lp["tokens"][0], lp["token_logprobs"][0], lp["top_logprobs"][0])


def parse_step(token, logprob, top):
    selected = token_id(token)
    if not isinstance(top, dict) or any(type(v) not in (int,float) for v in [logprob,*top.values()]):
        raise ValueError("missing/nonnumeric logprob")
    scores = {token_id(key): float(value) for key, value in top.items()}
    if len(scores) != len(top):
        raise ValueError("duplicate canonical token ID")
    value = float(logprob)
    if selected in scores and abs(scores[selected] - value) > 1e-6:
        raise ValueError("inconsistent selected-token logprob")
    scores[selected] = value
    validate_scores(selected, scores)
    return selected, scores


def validate_scores(selected, scores):
    if not isinstance(scores, dict) or selected not in scores or len(scores) < 2:
        raise ValueError("missing selected token or top-2 logprobs")
    if any(not isinstance(k, str) or not k.isdecimal() or str(int(k)) != k or
           not isinstance(v, (int, float)) or isinstance(v, bool) or
           not math.isfinite(v) or v <= -9999.0 or v > 1e-5 for k, v in scores.items()):
        raise ValueError("invalid token id/logprob")
    if scores[selected] < max(scores.values()) - 1e-5:
        raise ValueError("temperature=0 returned a non-maximal token")


def collect(a):
    cases = json.loads(pathlib.Path(a.cases).read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty JSON list")
    seen = set()
    for case in cases:
        name, ids = case["id"], case["ids"]
        if (not isinstance(name, str) or not name or name in seen or
                not isinstance(ids, list) or not ids or
                any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("cases require unique names and nonempty nonnegative integer token ids")
        seen.add(name)
    if a.repeats < 2 or not 2 <= a.logprobs <= 20:
        raise ValueError("need >=2 repeats and 2..20 logprobs")
    manifest = {case["id"]: digest(case["ids"]) for case in cases}
    matrix = dict(cases=manifest, repeats=a.repeats)
    params = dict(model=a.model, temperature=0, max_tokens=1, n=1,
                  seed=a.seed, logprobs=a.logprobs, add_special_tokens=False,
                  return_tokens_as_token_ids=True)
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    # Exclusive create: do not silently append partial or duplicate trials.
    with pathlib.Path(a.output).open("x") as out:
        for trial in range(a.repeats):
            ordered = cases.copy()
            random.Random(a.seed + trial).shuffle(ordered)
            for case in ordered:
                ids = case["ids"]
                request = urllib.request.Request(
                    a.url.rstrip("/") + "/v1/completions",
                    data=json.dumps(dict(params, prompt=ids)).encode(), headers=headers)
                with urllib.request.urlopen(request, timeout=a.timeout) as response:
                    selected, scores = parse_response(json.load(response), len(ids))
                row = dict(schema=SCHEMA, arm=a.arm, case=case["id"], trial=trial,
                           control_id=a.control_id, run_id=a.run_id, matrix=matrix, prompt_sha256=digest(ids),
                           prompt_tokens=len(ids), params=params,
                           selected=selected, logprobs=scores)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()


def load(path, arm):
    groups = {}
    meta = None
    for line in pathlib.Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["schema"] != SCHEMA or r["arm"] != arm:
            raise ValueError("schema/arm mismatch")
        if not isinstance(r["case"], str) or not r["case"] or type(r["trial"]) is not int or r["trial"] < 0:
            raise ValueError("invalid case/trial")
        if (type(r["prompt_tokens"]) is not int or r["prompt_tokens"] <= 0 or
                not re.fullmatch(r"[0-9a-f]{64}", r["prompt_sha256"])):
            raise ValueError("invalid prefix identity")
        validate_scores(r["selected"], r["logprobs"])
        m = (r["control_id"], r["params"], r["run_id"], r["matrix"])
        matrix = m[3]
        if (type(matrix.get("repeats")) is not int or matrix["repeats"] < 2 or
                not isinstance(matrix.get("cases"), dict) or
                matrix["cases"].get(r["case"]) != r["prompt_sha256"]):
            raise ValueError("invalid capture matrix/prefix")
        if not all(isinstance(x, str) and x for x in (m[0], m[2])):
            raise ValueError("missing control/run identity")
        p = m[1]
        if (p.get("temperature") != 0 or p.get("max_tokens") != 1 or
                p.get("n") != 1 or p.get("add_special_tokens") is not False or
                p.get("return_tokens_as_token_ids") is not True or
                type(p.get("logprobs")) is not int or p["logprobs"] < 2):
            raise ValueError("invalid fixed-prefix generation parameters")
        if meta is not None and meta != m:
            raise ValueError("mixed control, run or generation parameters")
        meta = m
        g = groups.setdefault(r["case"], {})
        if r["trial"] in g:
            raise ValueError("duplicate trial")
        if g and any((x["prompt_sha256"], x["prompt_tokens"]) !=
                     (r["prompt_sha256"], r["prompt_tokens"]) for x in g.values()):
            raise ValueError("prefix mismatch within case")
        g[r["trial"]] = r
    if not groups:
        raise ValueError("empty capture")
    matrix = meta[3]
    if set(groups) != set(matrix["cases"]) or any(
            set(g) != set(range(matrix["repeats"])) for g in groups.values()):
        raise ValueError("incomplete capture matrix")
    return meta, groups


def pair_metrics(pairs, anchor, stable):
    top1, support, gap, anchored_abs, stable_abs = [], [], [], [], []
    for a, b in pairs:
        x, y = a["logprobs"], b["logprobs"]
        top1.append(int(a["selected"] != b["selected"]))
        support.append(1 - len(x.keys() & y.keys()) / len(x.keys() | y.keys()))
        if all(k in x and k in y for k in stable):
            stable_abs.append(max(abs(x[k] - y[k]) for k in stable))
        if all(k in x and k in y for k in anchor):
            u, v = anchor
            gap.append(abs((x[u] - x[v]) - (y[u] - y[v])))
            anchored_abs.append(max(abs(x[k] - y[k]) for k in anchor))
    return dict(pairs=len(top1), top1_mismatch=sum(top1),
                top1_mismatch_rate=statistics.mean(top1) if top1 else None,
                support_distance_max=max(support, default=None),
                anchor_pairs=len(gap), gap_abs_max=max(gap, default=None),
                gap_abs_mean=statistics.mean(gap) if gap else None,
                anchor_logprob_abs_max=max(anchored_abs, default=None),
                stable_pairs=len(stable_abs),
                stable_logprob_abs_max=max(stable_abs, default=None))


def screen_samples(aa, bb, min_repeats=5, margin_nat=0., rate_margin=0.):
    """Compare logprobs only after the caller establishes identical history."""
    if not aa or not bb:
        raise ValueError("both arms require observed samples")
    # Stable anchor, independent of candidate. Compare raw logprob changes
    # and the gap of these same two token IDs even if their ranks reverse.
    anchor = sorted(aa[0]["logprobs"], key=lambda k: (-aa[0]["logprobs"][k], int(k)))[:2]
    stable = sorted(set.intersection(*(set(x["logprobs"]) for x in aa)), key=int)
    # The top-2 anchor covers the empty-intersection case too.
    stable = stable or anchor
    AA = pair_metrics(itertools.combinations(aa, 2), anchor, stable)
    AB = pair_metrics(itertools.product(aa, bb), anchor, stable)
    BB = pair_metrics(itertools.combinations(bb, 2), anchor, stable)
    excess, incomplete = [], []
    if min(len(aa), len(bb)) < min_repeats:
        incomplete.append("too_few_repeats")
    if any(x["anchor_pairs"] != x["pairs"] or not x["pairs"] for x in (AA, AB, BB)):
        incomplete.append("missing_anchor_logprobs")
    if any(x["stable_pairs"] != x["pairs"] for x in (AA, AB, BB)):
        incomplete.append("missing_stable_stock_logprobs")
    novel = sorted({x["selected"] for x in bb} - {x["selected"] for x in aa}, key=int)
    if novel:
        excess.append("candidate_top1_not_observed_in_stock")
    if AA["pairs"] and AB["pairs"]:
        for label, other in (("ab", AB), ("bb", BB)):
            for metric in ("gap_abs_max", "anchor_logprob_abs_max", "stable_logprob_abs_max"):
                if (AA[metric] is not None and other[metric] is not None
                        and other[metric] > AA[metric] + margin_nat + 1e-12):
                    excess.append(label + "_" + metric)
            if other["pairs"] and other["top1_mismatch_rate"] > AA["top1_mismatch_rate"] + rate_margin + 1e-12:
                excess.append(label + "_top1_mismatch_rate")
            if other["pairs"] and other["support_distance_max"] > AA["support_distance_max"] + 1e-12:
                excess.append(label + "_top_support_distance_max")
    status = ("EXCEEDS_OBSERVED_AA" if excess else
              "INCONCLUSIVE" if incomplete else "NO_EXCESS_OBSERVED")
    return dict(status=status, stock_samples=len(aa), candidate_samples=len(bb),
        anchor=anchor, stable_stock_token_ids=stable, novel_candidate_top1=novel,
        stock_aa=AA, stock_candidate_ab=AB, candidate_bb=BB,
        excess=excess, incomplete=incomplete)


def compare(stock, candidate, min_repeats=5, margin_nat=0., rate_margin=0.):
    if min_repeats < 2 or not math.isfinite(margin_nat) or margin_nat < 0 or not 0 <= rate_margin <= 1:
        raise ValueError("invalid repeat/measurement margins")
    am, A = load(stock, "stock")
    bm, B = load(candidate, "candidate")
    if am[:2] != bm[:2] or am[2] == bm[2] or set(A) != set(B):
        raise ValueError("control, generation params, run identity or case mismatch")
    if am[3]["repeats"] != bm[3]["repeats"]:
        raise ValueError("unmatched trial indices: repeat matrix")
    report = dict(control_id=am[0], stock_run=am[2], candidate_run=bm[2],
                  params=am[1], min_repeats=min_repeats, margin_nat=margin_nat,
                  top1_rate_margin=rate_margin, cases={},
                  deployment_gate="NOT_EVALUATED")
    for name in sorted(A):
        a, b = A[name], B[name]
        if set(a) != set(b) or set(a) != set(range(len(a))):
            raise ValueError("unmatched or incomplete trial indices: " + name)
        aa, bb = list(a.values()), list(b.values())
        if (a[0]["prompt_sha256"], a[0]["prompt_tokens"]) != (b[0]["prompt_sha256"], b[0]["prompt_tokens"]):
            raise ValueError("prefix mismatch: " + name)
        report["cases"][name] = dict(
            screen_samples(aa, bb, min_repeats, margin_nat, rate_margin),
            repeats=len(a), prompt_sha256=a[0]["prompt_sha256"],
            prompt_tokens=a[0]["prompt_tokens"])
    statuses = {c["status"] for c in report["cases"].values()}
    report["status"] = ("EXCEEDS_OBSERVED_AA" if "EXCEEDS_OBSERVED_AA" in statuses else
                        "INCONCLUSIVE" if "INCONCLUSIVE" in statuses else "NO_EXCESS_OBSERVED")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", choices=("stock", "candidate"), required=True)
    for name in ("url", "model", "cases", "control-id", "run-id", "output"):
        c.add_argument("--" + name, required=True)
    c.add_argument("--repeats", type=int, default=5)
    c.add_argument("--logprobs", type=int, default=20)
    c.add_argument("--seed", type=int, default=2027)
    c.add_argument("--timeout", type=float, default=3600.)
    d = sub.add_parser("compare")
    d.add_argument("--stock", required=True)
    d.add_argument("--candidate", required=True)
    d.add_argument("--min-repeats", type=int, default=5)
    d.add_argument("--margin-nat", type=float, default=0.)
    d.add_argument("--rate-margin", type=float, default=0.)
    try:
        a = p.parse_args()
        if a.cmd == "collect":
            collect(a)
            return 0
        result = compare(a.stock, a.candidate, a.min_repeats, a.margin_nat, a.rate_margin)
        print(json.dumps(result, indent=2, allow_nan=False))
        return {"NO_EXCESS_OBSERVED": 0, "EXCEEDS_OBSERVED_AA": 1,
                "INCONCLUSIVE": 2}[result["status"]]
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"INVALID_OR_INCOMPLETE_CAPTURE: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
