"""Check TP8 evidence for the two reported shadow failures, never grant deployment."""
import argparse
import json
import re
from pathlib import Path


def assess(lines, case):
    covered = failures = records = malformed = aa = ab = 0
    layer = 7 if case == "image" else 3
    for line in lines:
        if "FAIL_PREFILL" in line or "SM80 prefill audit:" in line:
            failures += 1
            continue
        if "SM80_INDEXER_AUDIT " not in line:
            continue
        try:
            report, _ = json.JSONDecoder().raw_decode(line.split("SM80_INDEXER_AUDIT ",1)[1].lstrip())
            if report["kind"] != "prefill":
                continue
            records += 1
            if (report["status"] != "PASS" or report["failed_checks"] != {}
                    or report["stock_returned"] is not True):
                failures += 1
                continue
            if report["mode"] != "shadow-rows":
                continue
            checks = report["checks"]
            census = report["selection_deltas_per_rank"]
            if len(checks)!=8 or len(census)!=8 or any(len(c)!=12 for c in checks):
                malformed += 1
                continue
            if (any(v is not True for c in checks for v in c)
                    or report["repair_score_bits"] is not True
                    or report["repair_semantic_selection"] is not True):
                failures += 1
                continue
            rows = report["rows"]
            ties = report["cutoff_ties"]
            rejected = report["rejected_rows"]
            if not (0 <= ties <= rejected <= rows):
                failures += 1
                continue
            for rank in census:
                for arm in ("stock_aa","candidate_ab"):
                    counts = rank[arm]
                    values = [counts[k] for k in ("ordered_equal","order_only","tied_set_changed","unique_set_changed")]
                    if (any(type(v) is not int or v<0 for v in values)
                            or sum(values)!=rows or values[2]>ties or values[3]):
                        raise ValueError("inconsistent selection census")
            if case=="selective":
                if not (report["image_window"] is True and report["paged_owner"] is False
                        and report["key_reuse"] is True and report["chunk_requests"]==1
                        and report["mixed_decode"] is False and report["width"]>=4096
                        and report["layer"] and rejected>0):
                    continue
                if report["full_window_repair"] is True:
                    if report["recomputed_rows"]!=rows:
                        failures+=1
                    continue
                if (report["full_window_repair"] is not False or
                        report["tie_replay_scope"]!="partial" or report["recomputed_rows"]!=rejected):
                    failures+=1
                    continue
            elif case in ("multi","mixed"):
                # Require an actual model layer. Synthetic run_window calls lack one.
                if not (re.search(r"(?:^|[.])layers?[.]?[0-9]+(?:[.]|$)",report["layer"])
                        and 8 <= rows <= 12288 and report["width"]>=4096
                        and report["key_reuse"] is True and report["reused_pairs"]>0
                        and report["paged_owner"] is False
                        and type(report["chunk_requests"]) is int
                        and 1 <= report["chunk_requests"] <= 8):
                    continue
                if case=="mixed" and report["mixed_decode"] is not True:
                    continue
                if case=="multi" and report["chunk_requests"]<2:
                    continue
            elif not (rows==4096 and report["width"]==4096 and report["key_reuse"] is True
                    and report["reused_pairs"]>0 and re.search(
                        rf"(?:^|[.])(?:layers?[.]?)?{layer}(?:[.]|$)",report["layer"])):
                continue
            if case == "image":
                if report["image_window"] is not True or report["paged_owner"] is not False or not ties:
                    continue
            elif case=="paged" and (report["paged_owner"] is not True or report["image_window"] is not False or ties):
                continue
            if case!="selective" and rejected and (report["full_window_repair"] is not True or
                             report["recomputed_rows"]!=rows):
                failures += 1
                continue
            covered += 1
            aa += sum(c["stock_aa"]["tied_set_changed"] for c in census)
            ab += sum(c["candidate_ab"]["tied_set_changed"] for c in census)
        except (ValueError, TypeError, KeyError, AttributeError):
            malformed += 1
    status = ("FAIL" if failures else "INCONCLUSIVE" if malformed or not covered
              else "PASS_COMPONENT")
    return dict(case=case,status=status,records=records,covered=covered,failures=failures,
                malformed=malformed,tied_rank_rows_aa=aa,tied_rank_rows_ab=ab,
                model_quality_gate="NOT_EVALUATED")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=["image","paged","multi","mixed","selective"])
    p.add_argument("logs",type=Path,nargs="+")
    a=p.parse_args()
    def lines():
        for path in a.logs:
            with path.open(errors="replace") as f:
                yield from f
    result=assess(lines(),a.case)
    print(json.dumps(result,sort_keys=True))
    raise SystemExit({"PASS_COMPONENT":0,"FAIL":1,"INCONCLUSIVE":2}[result["status"]])
