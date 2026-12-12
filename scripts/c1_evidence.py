#!/usr/bin/env python3
"""Pair detailed C1 benchmark artifacts and diagnose matched prefill profiles.

Offline diagnostics only. No model, launch configuration or runtime changes.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def positive_int(x):
    return type(x) is int and x > 0


def positive_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def percentile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def bench_trial(d, output, requests=8):
    """Validate pinned vLLM --save-detailed generation output, not filename length."""
    if not positive_int(requests) or not positive_int(output):
        raise ValueError("need positive request and output counts")
    if d.get("completed") != requests or d.get("failed") != 0:
        raise ValueError("incomplete benchmark")
    inp, out = d.get("input_lens"), d.get("output_lens")
    ttft, latency = d.get("ttfts"), d.get("latencies")
    if any(not isinstance(x, list) or len(x) != requests for x in (inp, out, ttft, latency)):
        raise ValueError("missing per-request detailed benchmark data")
    if not all(positive_int(x) for x in inp + out) or any(x != output for x in out):
        raise ValueError("invalid actual token lengths")
    if d.get("total_input_tokens", d.get("total_input")) != sum(inp):
        raise ValueError("input token total mismatch")
    if d.get("total_output_tokens", d.get("total_output")) != sum(out):
        raise ValueError("output token total mismatch")
    if (not all(positive_number(x) for x in ttft + latency)
            or any(b < a or (output > 1 and b == a) for a, b in zip(ttft, latency))):
        raise ValueError("invalid per-request timestamps")
    errors = d.get("errors")
    if errors is not None and (not isinstance(errors, list) or len(errors) != requests or any(errors)):
        raise ValueError("benchmark contains request errors")
    result = dict(input_lens=inp, output_lens=out, ttft_ms=[1000*x for x in ttft],
                  median_ttft_ms=1000*median(ttft), p95_ttft_ms=1000*percentile(ttft, .95))
    if output > 1:
        tpot = [1000 * (b - a) / (n - 1) for a, b, n in zip(ttft, latency, out)]
        result.update(tpot_ms=tpot, median_tpot_ms=median(tpot), p95_tpot_ms=percentile(tpot, .95))
    return result


def load_trials(directory, label, context, output, repeats):
    if not positive_int(context) or not positive_int(repeats):
        raise ValueError("invalid context/repeats")
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in label):
        raise ValueError("invalid label")
    return [bench_trial(json.loads((Path(directory)/f"{label}-i{context}-c1-r{i}.json").read_text()), output)
            for i in range(repeats)]


def observed_lengths(trials):
    vals = [n for row in trials for n in row["input_lens"]]
    if not vals:
        raise ValueError("empty trial evidence")
    return dict(observed_input_tokens_min=min(vals), observed_input_tokens_max=max(vals),
                observed_input_tokens_median=median(vals),
                observed_input_tokens_by_repeat=[row["input_lens"] for row in trials])


def compare_trials(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise ValueError("incomplete paired repeats")
    pairs = []
    for i, (a, b) in enumerate(zip(reference, candidate)):
        if a["input_lens"] != b["input_lens"] or a["output_lens"] != b["output_lens"]:
            raise ValueError(f"repeat {i}: observed per-request lengths differ")
        metrics = {}
        keys = ("median_ttft_ms", "p95_ttft_ms")
        if a["output_lens"][0] > 1:
            keys += ("median_tpot_ms", "p95_tpot_ms")
        for key in keys:
            x, y = a[key], b[key]
            metrics[key] = dict(reference=x, candidate=y, ratio=y/x, delta_ms=y-x)
        pairs.append(dict(repeat=i, metrics=metrics))
    return dict(**observed_lengths(reference), repeats=len(pairs), pairs=pairs,
                median_paired_ratios={k:median(p["metrics"][k]["ratio"] for p in pairs)
                                      for k in pairs[0]["metrics"]},
                status="DIAGNOSTIC_ONLY", note="Length matching is not prompt identity. "
                "Use identical dataset seeds, image/checkpoint, exclusive server, cache and settings. "
                "Pinned input_lens uses server usage when returned; missing usage may fall back to dataset count. "
                "Do not certify speed from this report alone; repeat A/A and check quality and capacity.")


def match_profiles(reference, candidate):
    """Compare already validated per-step summaries, in execution order."""
    if not reference or len(reference) != len(candidate):
        raise ValueError("unmatched sampled steps")
    samples = []
    for a, b in zip(reference, candidate):
        if (a["shape"] != b["shape"] or a["layout"] != b["layout"]
                or a["kinds"] != b["kinds"]):
            raise ValueError("different scheduler shape, PP layout or layer kinds")
        ac, bc = a["components"], b["components"]
        if ac.keys() != bc.keys():
            raise ValueError("different component coverage")
        delta = {k:bc[k]-ac[k] for k in ac}
        # Indexer timings are nested and may be absent on auxiliary streams.
        # Never subtract partial or differently selected coverage.
        ia, ib = a["indexer"], b["indexer"]
        nested = None
        if (ia["expected_dsa_layers"] > 0
                and ia["expected_dsa_layers"] == ib["expected_dsa_layers"]
                and ia["observed_dsa_layers"] == ia["expected_dsa_layers"]
                and ib["observed_dsa_layers"] == ib["expected_dsa_layers"]):
            nested = ib["observed_sum_ms"] - ia["observed_sum_ms"]
        samples.append(dict(shape=a["shape"], reference_step=a["step"], candidate_step=b["step"],
                            reference_ms=ac, candidate_ms=bc, delta_ms=delta,
                            layer_sum_delta_ms=sum(delta.values()),
                            nested_indexer_delta_ms=nested,
                            nested_indexer_coverage=[ia,ib],
                            reference_stage_span_ms=a["stage_span_ms"],
                            candidate_stage_span_ms=b["stage_span_ms"]))
    sums = {k:sum(s["delta_ms"][k] for s in samples) for k in samples[0]["delta_ms"]}
    return dict(samples=samples, sample_count=len(samples), sampled_component_delta_ms=sums,
                sampled_layer_sum_delta_ms=sum(sums.values()),
                components_ranked_by_added_ms=sorted(sums, key=lambda k:sums[k], reverse=True),
                status="DIAGNOSTIC_ONLY", note="Sum of sampled inclusive per-layer spans on each arm's slowest TP lane; "
                "not TTFT or a PP critical path. Nested indexer is excluded from totals. "
                "Eager profile overhead and lane changes may affect differences; verify uninstrumented TTFT separately.")


def profile_steps(rows, label):
    # Reuse the existing all-rank/layer and nested component validators.
    from sm80_pp_plan import aggregate_layer_profiles, component_summary
    rows = [r for r in rows if r["label"] == label]
    validated = aggregate_layer_profiles(rows, label)
    if validated["phase"] != "prefill":
        raise ValueError("requires prefill profiles")
    groups = {}
    for row in rows:
        groups.setdefault(row["step"], []).append(row)
    result = []
    for step, group in sorted(groups.items()):
        shape = [group[0][k] for k in ("rows", "context_before", "context_after", "spec_tokens")]
        agg = aggregate_layer_profiles(group, label)
        comp = component_summary(group, label)
        result.append(dict(step=step, shape=shape, layout=agg["baseline"], kinds=agg["kinds"],
                           components=comp["components_ms"], indexer=comp["nested_indexer"],
                           stage_span_ms=agg["stage_span_ms"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--dir", type=Path, default=Path("reports"))
    b.add_argument("--reference", required=True)
    b.add_argument("--candidate", required=True)
    b.add_argument("--context", type=int, required=True, help="filename's requested length, not actual length")
    b.add_argument("--output", type=int, default=512)
    b.add_argument("--repeats", type=int, default=3)
    f = sub.add_parser("prefill")
    f.add_argument("--reference", nargs="+", required=True, metavar="ARG", help="LABEL LOG [LOG ...]")
    f.add_argument("--candidate", nargs="+", required=True, metavar="ARG", help="LABEL LOG [LOG ...]")
    for mode in (b, f):
        mode.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("use a fresh output path")
    if a.mode == "bench":
        if a.reference == a.candidate:
            p.error("distinct run labels required, including A/A")
        ref = load_trials(a.dir, a.reference, a.context, a.output, a.repeats)
        cand = load_trials(a.dir, a.candidate, a.context, a.output, a.repeats)
        result = compare_trials(ref, cand)
        result.update(requested_context=a.context, reference=a.reference, candidate=a.candidate)
    else:
        from sm80_pp_plan import records, MARKER
        if min(len(a.reference), len(a.candidate)) < 2 or a.reference[0] == a.candidate[0]:
            p.error("distinct LABEL and log paths required for both arms")
        rl, *rp = a.reference
        cl, *cp = a.candidate
        result = match_profiles(profile_steps(records(rp, MARKER), rl), profile_steps(records(cp, MARKER), cl))
        result.update(reference=rl, candidate=cl)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(a.out)


if __name__ == "__main__":
    main()
