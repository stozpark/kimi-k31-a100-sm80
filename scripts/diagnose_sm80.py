#!/usr/bin/env python3
"""Summarize SM80 stage/layer costs and compare two serial requests."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(records):
    buckets = defaultdict(list)
    for r in records:
        buckets[r["request"],r["phase"]].append(r)
    result = []
    for (request,phase), rows in sorted(buckets.items()):
        stages, layers, names = defaultdict(list), defaultdict(list), Counter()
        ranks, trials = defaultdict(set), set()
        kernels = []
        for r in rows:
            stage = r["stage"]
            trials.add(r["trial"])
            key = r["context_before"],r["rows"],r["spec_tokens"]
            ranks[key].add((stage,r["tp_rank"]))
            stages[stage].append(r["stage_span_ms"])
            if "kernels_ms" in r:
                kernels.append(dict(stage=stage,context=r["context_after"],
                                    top=Counter(r["kernels_ms"]).most_common(15)))
            names.update(x["name"] for x in r["trace"])
            for x in r["layers"]:
                layers[x["layer"]].append(x)
        costs = []
        for i, group in sorted(layers.items()):
            item = dict(layer=i,kind=group[0]["kind"],ms=median(x["ms"] for x in group))
            for k in ("attention_ms","indexer_ms","mlp_ms"):
                values = [x.get("components",{}).get(k) for x in group]
                item[k] = median(values) if all(v is not None for v in values) else None
            costs.append(item)
        expected = rows[0]["pp"] * rows[0]["tp"]
        result.append(dict(request=request,phase=phase,trials=sorted(trials),
            steps=len(ranks), incomplete_hooks=sum(not r["complete"] for r in rows),
            missing_ranks=sum(expected-len(v) for v in ranks.values()),
            trace_counts=dict(names),kernel_samples=kernels,
            stage_median_ms={k:median(v) for k,v in stages.items()},
            slow_layers=sorted(costs,key=lambda x:-x["ms"])[:10],layers=costs))
    return result


def compare(records, a, b):
    def index(req):
        result = {}
        for r in records:
            if r["request"] != req:
                continue
            key = (r["phase"],r["context_before"],r["rows"],r["spec_tokens"],
                   r["stage"],r["tp_rank"])
            if key in result:
                raise ValueError("duplicate step; use a fresh diagnostic directory")
            result[key] = r
        if not result:
            raise ValueError(f"no samples for request {req}")
        return result

    left, right = index(a),index(b)
    out = {}
    for phase in ("prefill","decode"):
        keys = sorted(k for k in left.keys() | right.keys() if k[0] == phase)
        counts, first, differences = Counter(), {}, []
        matched = 0
        for key in keys:
            if key not in left or key not in right:
                counts["unmatched_step"] += 1
                continue
            x,y = left[key],right[key]
            if x.get("trace_schema",1) != y.get("trace_schema",1):
                counts["incompatible_trace_schema"] += 1
                continue
            if x.get("attn_res_live_blocks",{}) != y.get("attn_res_live_blocks",{}):
                counts["incompatible_residual_blocks"] += 1
                continue
            if not x["complete"] or not y["complete"]:
                counts["incomplete_layer_hooks"] += 1
                continue
            def signature(r):
                return [(e["name"],e["layer"],e["shape"],e["dtype"]) for e in r["trace"]]
            if not x["trace"] or signature(x) != signature(y):
                counts["unaligned_trace"] += 1
                continue
            matched += 1
            for j,(u,v) in enumerate(zip(x["trace"],y["trace"])):
                # Legacy records hashed entire block-residual allocations.
                # Future blocks are intentionally unwritten, so their hash
                # cannot establish a difference in the model's live state.
                # Old records contain no per-layer valid-block count.
                if (x.get("trace_schema",1) == 1 and u["name"] in ("input2","output2")
                        and len(u["shape"]) == 3):
                    counts["legacy_unmasked_residual_skipped"] += 1
                    continue
                if u["bits"] == v["bits"]:
                    continue
                reason = ("order_only" if u["multiset"] == v["multiset"] else
                          "multiset_changed") if "multiset" in u else "bits_changed"
                name = u["name"]
                counts[name+"/"+reason] += 1
                differences.append((key[1],u["layer"],j,key[5],key[4],name,reason))
        for ctx,layer,_,tp,stage,name,reason in sorted(differences):
            point = dict(context_before=ctx,layer=layer,stage=stage,tp=tp,name=name,reason=reason)
            first.setdefault("any",point)
            first.setdefault(name,point)
            if reason != "order_only":
                first.setdefault("non_order",point)
        out[phase] = dict(matched_rank_steps=matched,counts=dict(counts),first=first)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--compare", nargs=2, type=int, metavar=("LEFT","RIGHT"))
    a = p.parse_args()
    records = []
    for path in sorted(a.directory.glob("stage*-tp*.jsonl")):
        with path.open() as src:
            records.extend(json.loads(line) for line in src)
    if not records:
        p.error("no completed diagnostic steps")
    result = dict(summary=summarize(records))
    if a.compare:
        result["comparison"] = compare(records,*a.compare)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
