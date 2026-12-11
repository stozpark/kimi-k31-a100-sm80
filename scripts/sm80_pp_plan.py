#!/usr/bin/env python3
"""Offline robust contiguous Kimi PP partition from complete layer profiles.

No automatic launch/repartition. Memory constraints are optional additive
operator estimates; neither profiling nor this optimizer proves GPU capacity.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

LAYERS = 93
MARKER = "SM80_PP_LAYER_PROFILE "
WINDOW_MARKER = "SM80_PREFILL_WINDOW_STATS "


def records(paths, marker):
    decoder = json.JSONDecoder()
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line_no,line in enumerate(f,1):
                if marker in line:
                    try:
                        obj,_ = decoder.raw_decode(line.split(marker,1)[1].lstrip())
                    except ValueError as exc:
                        raise ValueError(f"{path}:{line_no}: truncated/invalid diagnostic JSON") from exc
                    if obj.get("schema") != 1:
                        raise ValueError("unsupported profile schema")
                    yield obj


def aggregate_layer_profiles(rows, label, *, n=LAYERS, tp=8):
    """Strictly match scheduler steps across all PP stages and TP lanes."""
    steps = {}
    for row in rows:
        if row["label"] != label:
            continue
        key = (row["stage"],row["tp_rank"])
        group = steps.setdefault(row["step"],{})
        if key in group and group[key] != row:
            raise ValueError("conflicting duplicate worker/step; use a unique run label")
        group[key] = row
    if not steps:
        raise ValueError(f"no layer records for {label}")
    samples = []
    spans = []
    shapes = []
    expected_cuts = None
    kinds = None
    phase = None
    for step,group in sorted(steps.items()):
        first = next(iter(group.values()))
        pp = first["pp"]
        keys = {(s,t) for s in range(pp) for t in range(tp)}
        if pp not in (3,4) or set(group) != keys:
            raise ValueError(f"step {step}: incomplete PP/TP worker coverage")
        shape = tuple(first[k] for k in ("phase","rows","context_before","context_after","spec_tokens"))
        if phase is None:
            phase = shape[0]
        if phase != shape[0]:
            raise ValueError("one scenario must have one phase")
        offset = 0
        costs = []
        kinds_step = []
        cuts = []
        span = []
        for s in range(pp):
            stage = [group[s,t] for t in range(tp)]
            lo,hi = stage[0]["start_layer"],stage[0]["end_layer"]
            if lo != offset or not lo < hi <= n:
                raise ValueError("non-contiguous/incomplete global layer ranges")
            stage_costs = []
            stage_kinds = None
            for x in stage:
                if (not x["complete"] or x["tp"] != tp or x["pp"] != pp
                        or (x["start_layer"],x["end_layer"]) != (lo,hi)
                        or tuple(x[k] for k in ("phase","rows","context_before","context_after","spec_tokens")) != shape):
                    raise ValueError(f"step {step}: layer hooks bypassed or scheduling metadata mismatch")
                layers = x["layers"]
                if [v["layer"] for v in layers] != list(range(lo,hi)):
                    raise ValueError("incomplete/duplicate layer IDs")
                ms = [float(v["ms"]) for v in layers]
                if not all(math.isfinite(v) and v >= 0 for v in ms):
                    raise ValueError("invalid layer times")
                layer_kinds = [v["kind"] for v in layers]
                if stage_kinds is None:
                    stage_kinds = layer_kinds
                if stage_kinds != layer_kinds:
                    raise ValueError("inconsistent attention layer kinds")
                stage_costs.append(ms)
            costs.extend(max(values) for values in zip(*stage_costs))
            kinds_step.extend(stage_kinds)
            measured_spans = [float(x["stage_span_ms"]) for x in stage]
            if not all(math.isfinite(x) and x >= 0 for x in measured_spans):
                raise ValueError("invalid stage span")
            span.append(max(measured_spans))
            cuts.append(hi-lo)
            offset = hi
        if offset != n:
            raise ValueError("missing final layers")
        if expected_cuts is None:
            expected_cuts,kinds = cuts,kinds_step
        if cuts != expected_cuts or kinds != kinds_step:
            raise ValueError("profile mixes model layouts or layer types")
        samples.append(costs)
        spans.append(span)
        shapes.append(shape)
    cost = [median(x) for x in zip(*samples)]
    if sum(cost) <= 0:
        raise ValueError("zero aggregate layer cost")
    return dict(label=label,phase=phase,layer_ms=cost,kinds=kinds,
                samples=len(samples),baseline=expected_cuts,
                rows_range=[min(x[1] for x in shapes),max(x[1] for x in shapes)],
                context_range=[min(x[3] for x in shapes),max(x[3] for x in shapes)],
                stage_span_ms=[median(x) for x in zip(*spans)])


def component_summary(rows, label, *, n=LAYERS, tp=8):
    """Decompose sampled layer spans on each layer's slowest measured TP lane.

    This is a sum of inclusive layer spans, not end-to-end TTFT or PP wall
    time. Indexer is nested within DSA and is never added to the total.
    """
    rows = [x for x in rows if x["label"] == label]
    validated = aggregate_layer_profiles(rows,label,n=n,tp=tp)
    by_step = {}
    for x in rows:
        if not x.get("component_profile") or x["phase"] != "prefill":
            raise ValueError("component summary requires complete prefill component profiles")
        group = by_step.setdefault(x["step"],{})
        group[x["stage"],x["tp_rank"]] = x
    keys = ("kda_attention","dsa_attention","other_attention",
            "moe","dense_mlp","other_mlp","layer_remainder")
    def accum():
        return dict.fromkeys(keys,0.0)
    sums = accum()
    stages = {}
    total = 0.0
    indexer_ms = 0.0
    dsa_ms_observed = 0.0
    expected = observed = 0
    for group in by_step.values():
        pp = next(iter(group.values()))["pp"]
        for stage in range(pp):
            stage_sum = stages.setdefault(stage,accum())
            lanes = [group[stage,r]["layers"] for r in range(tp)]
            for candidates in zip(*lanes):
                # Validate all lanes, not only the selected slowest one.
                for entry in candidates:
                    c = entry.get("components")
                    if not c:
                        raise ValueError("missing component timings")
                    a,m,i = c["attention_ms"],c["mlp_ms"],c["indexer_ms"]
                    if (a is None or m is None or not all(
                            math.isfinite(v) and v>=0 for v in (a,m))
                            or a+m>entry["ms"]+0.01
                            or not isinstance(c["mlp_kind"],str)
                            or type(c["indexer_expected"]) is not bool
                            or (i is not None and (not c["indexer_expected"]
                                or not math.isfinite(i) or i<0 or i>a+0.01))):
                        raise ValueError("incomplete or invalid component span")
                if len({(v["components"]["mlp_kind"],v["components"]["indexer_expected"])
                        for v in candidates}) != 1:
                    raise ValueError("component module types differ across TP ranks")
                e = max(candidates,key=lambda x:x["ms"])
                c = e["components"]
                a,m = c["attention_ms"],c["mlp_ms"]
                ak = {"KimiK3DeltaAttention":"kda_attention",
                      "KimiK3DSAAttention":"dsa_attention"}.get(e["kind"],"other_attention")
                mk = {"KimiMoE":"moe","KimiMLP":"dense_mlp"}.get(c["mlp_kind"],"other_mlp")
                # Allow small signed timing residuals rather than manufacture
                # a nonnegative decomposition by independently rounding spans.
                for k,v in ((ak,a),(mk,m),("layer_remainder",e["ms"]-a-m)):
                    sums[k]+=v
                    stage_sum[k]+=v
                total+=e["ms"]
                if ak == "dsa_attention":
                    expected+=1
                    if c["indexer_ms"] is not None:
                        observed+=1
                        indexer_ms+=c["indexer_ms"]
                        dsa_ms_observed+=a
    count = validated["samples"]
    if total<=0:
        raise ValueError("zero layer component span")
    return dict(samples=count,
                denominator="sum of matched per-layer slowest-TP inclusive CUDA-event spans",
                mean_layer_sum_ms=total/count,
                components_ms={k:v/count for k,v in sums.items()},
                fractions={k:v/total for k,v in sums.items()},
                stage_component_ms={str(s):{k:v/count for k,v in x.items()} for s,x in stages.items()},
                nested_indexer=dict(observed_dsa_layers=observed,expected_dsa_layers=expected,
                                    observed_fraction=observed/expected if expected else None,
                                    observed_sum_ms=indexer_ms,
                                    observed_parent_sum_ms=dsa_ms_observed,
                                    fraction_of_observed_parent=indexer_ms/dsa_ms_observed if dsa_ms_observed else None),
                gate="DIAGNOSTIC_ONLY_NOT_TTFT_ATTRIBUTION")


def prefixes(values):
    out = [0]
    for v in values:
        out.append(out[-1]+v)
    return out


def validate_memory(memory,n,p):
    if memory is None:
        return
    for key,count in (("layer_bytes",n),("stage_fixed_bytes",p),("stage_budget_bytes",p)):
        values = memory[key]
        if len(values) != count or any(type(v) is not int or v < 0 for v in values):
            raise ValueError(f"invalid {key}")


def optimize(scenarios, p, *, forbidden=(), memory=None, baseline=None):
    """Exact minimax DP on contiguous cuts, weighted normalized scenarios.

    Objective: min max_(stage,scenario) weight_s * stage_layer_ms / (total_s/p).
    Layer costs additive, no reordering. Stage span measurements are NOT
    added, because they include input waits and would double-count compute.
    """
    if not scenarios or p < 1:
        raise ValueError("scenarios and positive stages required")
    n = len(scenarios[0]["layer_ms"])
    if p > n:
        raise ValueError("too many stages")
    validate_memory(memory,n,p)
    blocked = set(forbidden)
    if any(not 1 <= x < n for x in blocked):
        raise ValueError("forbidden cut outside internal layer boundary")
    costs = []
    for s in scenarios:
        v = s["layer_ms"]
        w = float(s["weight"])
        if (len(v)!=n or not math.isfinite(w) or w<=0
                or not all(math.isfinite(x) and x>=0 for x in v) or sum(v)<=0):
            raise ValueError("invalid scenario weight/cost")
        costs.append((prefixes(v),w*p/sum(v)))
    mem = prefixes(memory["layer_bytes"]) if memory else None

    def fits(stage,i,j):
        return (mem is None or mem[j]-mem[i]+memory["stage_fixed_bytes"][stage]
                <= memory["stage_budget_bytes"][stage])

    def edge(i,j):
        return max((pref[j]-pref[i])*w for pref,w in costs)

    # DP frontier: best objective for first j layers over s stages.
    states = {0:(0.0,())}
    for stage in range(p):
        nxt = {}
        for i,(old,cuts) in states.items():
            for j in range(i+1,n-(p-stage-1)+1):
                if (j == n) != (stage == p-1) or j in blocked or not fits(stage,i,j):
                    continue
                candidate = (max(old,edge(i,j)),cuts+(j,))
                if j not in nxt or candidate < nxt[j]:
                    nxt[j] = candidate
        states = nxt
    if n not in states:
        raise ValueError("no feasible contiguous partition under supplied constraints")
    score,cuts = states[n]
    counts = [b-a for a,b in zip((0,)+cuts[:-1],cuts)]

    def describe(parts):
        if len(parts)!=p or any(x<1 for x in parts) or sum(parts)!=n:
            raise ValueError("baseline must contain positive stage sizes summing to layer count")
        points = prefixes(parts)
        return dict(parts=parts,
                    objective=max(edge(i,j) for i,j in zip(points,points[1:])),
                    constraints_fit=all(j not in blocked and fits(s,i,j)
                        for s,(i,j) in enumerate(zip(points,points[1:]))),
                    stage_memory_bytes=[mem[j]-mem[i]+memory["stage_fixed_bytes"][s]
                        for s,(i,j) in enumerate(zip(points,points[1:]))] if memory else None,
                    scenarios=[dict(label=s["label"],
                        stage_layer_ms=[pref[j]-pref[i] for i,j in zip(points,points[1:])],
                        bottleneck_layer_ms=max(pref[j]-pref[i] for i,j in zip(points,points[1:])))
                        for s,(pref,_) in zip(scenarios,costs)])

    result = dict(candidate=describe(counts),objective=score,
                  memory_constraints_supplied=memory is not None,
                  deployment_gate="PENDING_REAL_MODEL_REPARTITION_AND_MEMORY",
                  launch_hint="--pp-layers "+",".join(map(str,counts)))
    if baseline is not None:
        result["baseline"] = describe(baseline)
    return result


def summarize_windows(rows, expected_stages=None):
    """Use the newest cumulative snapshot per worker; no double-counting."""
    latest = {}
    for x in rows:
        key = (x["stage"],x["rank"],x["run"])
        if key in latest and latest[key]["windows"] == x["windows"] and latest[key]!=x:
            raise ValueError("conflicting duplicate window snapshot")
        if key not in latest or latest[key]["windows"] < x["windows"]:
            latest[key] = x
    if not latest:
        raise ValueError("no prefill window records")
    if len({x["mode"] for x in latest.values()}) != 1:
        raise ValueError("do not mix shape/live profiling runs")
    stages = [x["stage"] for x in latest.values()]
    if len(stages) != len(set(stages)):
        raise ValueError("multiple worker runs per stage; use one server run")
    by_route = {}
    hist = {}
    fields = ("windows","rows","allocated_pairs","live_pairs","live_windows",
              "rejected_rows","recomputed_rows")
    for x in latest.values():
        if sum(b["windows"] for b in x["bins"]) != x["windows"]:
            raise ValueError("inconsistent cumulative histogram")
        for b in x["bins"]:
            route = b["route"]+":"+b["reason"]
            key = (route,b["rows_log2"],b["width_log2"])
            for dest,k in ((by_route,route),(hist,key)):
                a = dest.setdefault(k,{f:0 for f in fields})
                for f in fields:
                    a[f] += b[f]
    total = sum(v["windows"] for v in by_route.values())
    pairs = sum(v["allocated_pairs"] for v in by_route.values())
    active = [v for k,v in by_route.items() if k.startswith(("shadow:","guarded:","local_pair:"))]
    eligible = sum(v["windows"] for v in active)
    live_windows = sum(v["live_windows"] for v in by_route.values())
    live_pairs = sum(v["live_pairs"] for v in by_route.values())
    return dict(denominator="observed dense SM80 FP32 pure-prefill windows, layer-window weighted",
                workers=len(latest),stages=sorted(stages),windows=total,
                candidate_window_fraction=eligible/total if total else None,
                candidate_allocated_pair_fraction=(sum(v["allocated_pairs"] for v in active)/pairs if pairs else None),
                live_pairs=live_pairs if live_windows==total else None,
                candidate_live_pair_fraction=(sum(v["live_pairs"] for v in active)/live_pairs
                                              if live_windows==total and live_pairs else None),
                missing_stage_logs=(sorted(set(range(expected_stages))-set(stages))
                                    if expected_stages is not None else None),
                allocated_pairs=pairs,by_route=by_route,
                stage_bins=[dict(stage=x["stage"], bins=x["bins"]) for x in latest.values()],
                histogram=[dict(route=k[0],rows_log2=k[1],width_log2=k[2],**v)
                           for k,v in sorted(hist.items())],
                gate="DIAGNOSTIC_ONLY_NOT_MODEL_QUALIFICATION")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows",nargs="+",help="summarize cumulative window logs from one run")
    p.add_argument("--scenario",nargs="+",action="append",metavar="ARG",
                   help="LABEL WEIGHT LOG [LOG ...]; repeat for independent phases/contexts")
    p.add_argument("--components",action="store_true",help="include component breakdown from prefill layer profiles")
    p.add_argument("--stages",type=int,choices=[3,4],default=3)
    p.add_argument("--baseline",help="comma-separated current layer counts")
    p.add_argument("--forbid-cut",type=int,action="append",default=[])
    p.add_argument("--memory",type=Path,help="JSON layer_bytes/stage_fixed_bytes/stage_budget_bytes")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if bool(a.windows)==bool(a.scenario):
        p.error("select --windows or --scenario")
    if a.windows and a.components:
        p.error("--components requires --scenario")
    if a.windows:
        result=summarize_windows(records(a.windows,WINDOW_MARKER),a.stages)
    else:
        scenarios=[]
        for args in a.scenario:
            if len(args)<3:
                p.error("--scenario needs LABEL WEIGHT LOG [LOG ...]")
            label,weight,*paths=args
            profile_rows=list(records(paths,MARKER))
            s=aggregate_layer_profiles(profile_rows,label)
            if a.components:
                s["components"]=component_summary(profile_rows,label)
            s["weight"]=float(weight)
            scenarios.append(s)
        if any(s["kinds"]!=scenarios[0]["kinds"] for s in scenarios):
            p.error("scenarios have different layer kinds")
        baseline=([int(x) for x in a.baseline.split(",")] if a.baseline else
                  scenarios[0]["baseline"] if len(scenarios[0]["baseline"])==a.stages else None)
        memory=json.loads(a.memory.read_text()) if a.memory else None
        result=optimize(scenarios,a.stages,forbidden=a.forbid_cut,memory=memory,baseline=baseline)
        result["profiles"]=scenarios
    out=json.dumps(result,indent=2,sort_keys=True)
    if a.out:
        a.out.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
