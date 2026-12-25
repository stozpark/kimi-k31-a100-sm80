"""Paired sequence-ID disagreement screen for bench_multi_seq JSON reports."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
from smoke_multi_seq import CASES
from stock_delta import pair_metrics
from decode_delta import first_difference,validate_row
from decode_trace import join,at_position

PHASES = ("cold","repeat","changed","changed_repeat")


def same_history_pair(rows,i):
    x,y,u,v=rows
    a0,a1,b0=(r["steps"][i] for r in (x,y,u))
    anchor=sorted(a0["logprobs"],key=lambda k:(-a0["logprobs"][k],int(k)))[:2]
    stable=sorted(set(a0["logprobs"]) & set(a1["logprobs"]),key=int) or anchor
    aa=pair_metrics([(a0,a1)],anchor,stable)
    ab=pair_metrics([(a0,b0)],anchor,stable)
    bb=(pair_metrics([(b0,v["steps"][i])],anchor,stable)
        if len(v["ids"])>i and v["ids"][:i]==x["ids"][:i] else None)
    metrics=("gap_abs_max","anchor_logprob_abs_max","stable_logprob_abs_max",
             "support_distance_max","top1_mismatch_rate")
    excess=[]
    for label,other in (("ab",ab),("bb",bb)):
        if other is not None:
            excess.extend(label+"_"+k for k in metrics if aa[k] is not None and other[k] is not None
                          and other[k]>aa[k]+1e-12)
    covered=all(m["anchor_pairs"] and m["stable_pairs"] for m in (aa,ab,bb) if m is not None)
    return dict(aa_at_same_history=aa,ab_at_same_history=ab,bb_at_same_history=bb,
                stock_anchor=anchor,aa_coverage="MEASURED" if covered else "INCONCLUSIVE",
                observed_excess=excess)


def decode_details(rows):
    """Per-pair first mismatch, AA reference only on the same actual history."""
    x,y,u,v=rows
    result={k:first_difference(l,r) for k,l,r in (("aa",x,y),("ab",x,u),("bb",u,v))}
    if result["ab"] and result["ab"]["kind"]=="token" and all("steps" in r for r in rows):
        i=result["ab"]["position"]
        if len(y["ids"])<=i or x["ids"][:i]!=y["ids"][:i]:
            result["ab"]["aa_at_same_history"]=None
            result["ab"]["aa_coverage"]="INCONCLUSIVE"
        else:
            result["ab"].update(same_history_pair(rows,i))
    return result


def history_screen(rows):
    """Descriptive per-request comparison, including identical-ID score drift.

    Stock phase/repeat supplies exactly one within-stock pair per request;
    this is not the independent repeated-history screen in decode_delta.py.
    """
    x,y,u,v=rows
    n=covered=0
    first_excess=None
    for i in range(min(len(r["ids"]) for r in (x,y,u))):
        if x["ids"][:i]!=y["ids"][:i] or x["ids"][:i]!=u["ids"][:i]:
            break
        m=same_history_pair(rows,i)
        n+=1
        covered+=m["aa_coverage"]=="MEASURED"
        if m["observed_excess"] and first_excess is None:
            first_excess=dict(position=i,**m)
    ab=first_difference(x,u)
    first_covered=ab is None or (ab["kind"]=="token" and ab["position"]<n and
                                     ab["logprob_status"]=="MEASURED" and
                                     same_history_pair(rows,ab["position"])["aa_coverage"]=="MEASURED")
    ab_positions=ab["position"]+1 if ab and ab["kind"]=="token" else min(len(x["ids"]),len(u["ids"]))
    differences=[first_difference(l,r) for l,r in ((x,y),(x,u),(u,v))]
    missing_first_scores=any(d and d["logprob_status"]!="MEASURED" for d in differences)
    return dict(positions=n,covered=covered,first_ab_divergence_covered=first_covered,
                uncalibrated_ab_positions=max(0,ab_positions-n),
                missing_first_difference_scores=missing_first_scores,first_observed_excess=first_excess)


def compare(a,b):
    if a == b or a.get("run_id") and a["run_id"] == b.get("run_id"):
        raise ValueError("separate server runs required")
    if any(a[k]!=b[k] for k in ("model","nonce","repeats")) or a["prefix"]:
        raise ValueError("need paired nonce, model, rounds and cache-off control")
    if not a["valid"] or not b["valid"] or not a["nonce"]:
        raise ValueError("invalid run")
    diagnostic = a.get("decode_logprobs",False)
    if diagnostic != b.get("decode_logprobs",False):
        raise ValueError("mixed ID-only and logprob capture")
    if diagnostic and any(type(r.get("spec")) is not int or not 0<=r["spec"]<=7 or r.get("graph") not in ("decode","eager") for r in (a,b)):
        raise ValueError("missing diagnostic spec width")
    rounds = a["repeats"]
    if type(rounds)!=int or rounds<1:
        raise ValueError("invalid repeats")
    if diagnostic:
        all_ids=[]
        expected_waves={f"{n}/{j}/{p}" for n in (1,2,4,8) for j in range(rounds) for p in PHASES}
        for run in (a,b):
            if set(run["waves"])!=expected_waves:
                raise ValueError("incomplete or extra diagnostic waves")
            all_ids.extend(r["response_id"] for wave in run["waves"].values() for r in wave["rows"])
        if len(set(all_ids))!=len(all_ids):
            raise ValueError("duplicate diagnostic request identity")
    output = {}
    for count in (1,2,4,8):
        for phase in PHASES:
            for image in (True,False):
                if count==1 and not image:
                    continue
                other = PHASES[PHASES.index(phase)^1]
                diffs = []
                first_differences = []
                lp_details=[]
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
                        if diagnostic:
                            for r in rows:
                                validate_row(r,512)
                                if any(not isinstance(r[k],str) or len(r[k])!=64 or
                                       any(ch not in "0123456789abcdef" for ch in r[k])
                                       for k in ("prompt_sha256","payload_sha256")):
                                    raise ValueError("missing/invalid prompt or multimodal payload identity")
                            if any(r[k]!=rows[0][k] for r in rows for k in ("prompt_sha256","payload_sha256")):
                                raise ValueError("rendered prompt or multimodal payload identity mismatch")
                            if len({r["response_id"] for r in rows}) != 4:
                                raise ValueError("duplicate response identity")
                            lp_details.append(dict(round=j,client=i,**history_screen(rows)))
                        detail = decode_details(rows)
                        if any(detail.values()):
                            first_differences.append(dict(round=j,client=i,**detail))
                        x,y,u,v = (r["ids"] for r in rows)
                        aa += x!=y
                        ab += x!=u
                        bb += u!=v
                        n += 1
                        delta.append(int(x!=u)-int(x!=y))
                    diffs.append(mean(delta))
                result = dict(n=n,aa=aa,ab=ab,bb=bb,excess_rate=mean(diffs),
                              status="INCONCLUSIVE",rounds=rounds,
                              first_differences=first_differences,
                              logprob_gate="NOT_EVALUATED")
                if diagnostic:
                    lp_status=("REVIEW_OBSERVED_EXCESS" if any(r["first_observed_excess"] for r in lp_details) else
                               "INCONCLUSIVE" if any(r["positions"]!=r["covered"] or r["uncalibrated_ab_positions"] or r["missing_first_difference_scores"] or not r["first_ab_divergence_covered"] for r in lp_details) else
                               "NO_EXCESS_OBSERVED_DESCRIPTIVE")
                    result.update(logprob_gate=lp_status,history_screens=lp_details)
                if rounds>=10 and len(set(diffs))>1:
                    rng = random.Random(413)
                    samples = sorted(sum(rng.choices(diffs,k=rounds))/rounds for _ in range(5000))
                    result.update(bootstrap95=[samples[124],samples[4874]],
                                  status="REVIEW_EXCESS" if samples[124]>0 else "NO_CLEAR_EXCESS")
                elif rounds>=10 and diffs and diffs[0]>0:
                    # A constant positive observed difference was previously
                    # inconclusive despite every round exhibiting excess.
                    # No bootstrap/population claim for a degenerate sample.
                    result.update(status="REVIEW_EXCESS",bootstrap95=None,
                                  reason="all_rounds_observed_positive_excess")
                output[f"C{count}/{phase}/{'image' if image else 'text'}"]=result
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--control-log",action="append",default=[])
    p.add_argument("--candidate-log",action="append",default=[])
    args=p.parse_args()
    a,b = (json.loads(path.read_text()) for path in (args.control,args.candidate))
    report=compare(a,b)
    excess = any(v["status"]=="REVIEW_EXCESS" or v["logprob_gate"] in ("REVIEW_OBSERVED_EXCESS","INCONCLUSIVE") for v in report.values())
    if a.get("decode_logprobs"):
        traces = [join([r for wave in run["waves"].values() for r in wave["rows"]],
                       paths,run["spec"],"on" if run["prefix"] else "off",run["graph"])
                  for run,paths in ((a,args.control_log),(b,args.candidate_log))]
        events = {rid:ev for trace in traces if trace["status"]!="FAIL" for rid,ev in trace["request_events"].items()}
        for stratum in report.values():
            for item in stratum["first_differences"]:
                for key in ("aa","ab","bb"):
                    if item[key]:
                        for side in ("left","right"):
                            d=item[key]
                            d[side+"_scheduler"]=at_position(events.get(d[side+"_response_id"],[]),d["position"])
        mm_identities = {}
        missing_mm = []
        for run in (a,b):
            for wave in run["waves"].values():
                for row in wave["rows"]:
                    ev = events.get(row["response_id"])
                    if not ev or not ev[0]["mm_ids"] and row["image"]:
                        missing_mm.append(row["response_id"])
                        continue
                    mm_identities.setdefault(row["payload_sha256"],set()).add((tuple(ev[0]["mm_ids"]),tuple(map(tuple,ev[0]["mm_layout"]))))
        mismatches = sorted(k for k,v in mm_identities.items() if len(v)>1)
        input_gate = "FAIL" if mismatches else "INCONCLUSIVE" if missing_mm else "MATCH_OBSERVED_IDENTIFIERS"
        report.update(runtime_control=traces[0],runtime_candidate=traces[1],
                      processed_input_gate=input_gate,processed_input_mismatches=mismatches,
                      missing_processed_input_ids=missing_mm, deployment_gate="NOT_EVALUATED")
        excess |= input_gate != "MATCH_OBSERVED_IDENTIFIERS"
        excess |= any(t["status"]!="OBSERVED_SCHEDULER_INVARIANTS_PASS" for t in traces)
    print(json.dumps(report,indent=2,allow_nan=False))
    if excess:
        raise SystemExit(2)
