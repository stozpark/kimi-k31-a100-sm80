"""Paired sequence-ID disagreement screen for bench_multi_seq JSON reports."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
from smoke_multi_seq import CASES

PHASES = ("cold","repeat","changed","changed_repeat")


def compare(a,b):
    if a == b or a.get("run_id") and a["run_id"] == b.get("run_id"):
        raise ValueError("separate server runs required")
    if any(a[k]!=b[k] for k in ("model","nonce","repeats")) or a["prefix"]:
        raise ValueError("need paired nonce, model, rounds and cache-off control")
    if not a["valid"] or not b["valid"] or not a["nonce"]:
        raise ValueError("invalid run")
    rounds = a["repeats"]
    if type(rounds)!=int or rounds<1:
        raise ValueError("invalid repeats")
    output = {}
    for count in (1,2,4,8):
        for phase in PHASES:
            for image in (True,False):
                if count==1 and not image:
                    continue
                other = PHASES[PHASES.index(phase)^1]
                diffs = []
                aa = ab = bb = n = 0
                for j in range(rounds):
                    groups = [run["waves"][f"{count}/{j}/{p}"]["rows"]
                              for run in (a,b) for p in (phase,other)]
                    if any(len(g)!=count for g in groups):
                        raise ValueError("incomplete wave")
                    delta = []
                    for i,rows in enumerate(zip(*groups)):
                        if (i%2==0)!=image:
                            continue
                        index = (i+2)%8 if image and phase.startswith("changed") else i
                        expected = CASES[index][0]
                        for pos,r in enumerate(rows):
                            ids = r["ids"]
                            if (r["image"] is not image or r["expected"]!=expected or
                                r["answer"].lower().strip().rstrip(".!")!=expected or
                                r["finish"]!="stop" or r["n"]!=rows[0]["n"] or r["n"]<=4096 or
                                not isinstance(ids,list) or not ids or
                                any(type(t)!=int or t<0 for t in ids)):
                                raise ValueError("unmatched or malformed response")
                            hit = r["cached"]
                            p = other if pos%2 else phase
                            warm = p.endswith("repeat") or (not image and p=="changed")
                            if pos>=2 and b["prefix"]:
                                if type(hit)!=int or not 0<=hit<=r["n"] or (hit>=4096)!=warm:
                                    raise ValueError("invalid cache pattern")
                            elif hit not in (None,0):
                                raise ValueError("unexpected hit")
                        x,y,u,v = (r["ids"] for r in rows)
                        aa += x!=y
                        ab += x!=u
                        bb += u!=v
                        n += 1
                        delta.append(int(x!=u)-int(x!=y))
                    diffs.append(mean(delta))
                result = dict(n=n,aa=aa,ab=ab,bb=bb,excess_rate=mean(diffs),
                              status="INCONCLUSIVE",rounds=rounds)
                if rounds>=10 and len(set(diffs))>1:
                    rng = random.Random(413)
                    samples = sorted(sum(rng.choices(diffs,k=rounds))/rounds for _ in range(5000))
                    result.update(bootstrap95=[samples[124],samples[4874]],
                                  status="REVIEW_EXCESS" if samples[124]>0 else "NO_CLEAR_EXCESS")
                output[f"C{count}/{phase}/{'image' if image else 'text'}"]=result
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    args=p.parse_args()
    report=compare(json.loads(args.control.read_text()),json.loads(args.candidate.read_text()))
    print(json.dumps(report,indent=2))
    if any(v["status"]=="REVIEW_EXCESS" for v in report.values()):
        raise SystemExit(2)
