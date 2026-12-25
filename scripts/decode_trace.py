"""Validate and join opt-in pinned scheduler traces to API output positions."""
import json
from pathlib import Path

MARKER = "SM80_DECODE_TRACE "


def read_logs(paths):
    events = {}
    for path in paths:
        with Path(path).open() as f:
            for line in f:
                if MARKER not in line:
                    continue
                row = json.loads(line.split(MARKER,1)[1])
                if row["schema"] != 1:
                    raise ValueError("unknown scheduler trace schema")
                events.setdefault(row["request_id"], []).append(row)
    return events


def validate_event(e):
    def integer(value):
        if type(value) is not int or value < 0:
            raise ValueError("invalid scheduler count")
        return value
    def frontier(values):
        if not isinstance(values,list) or len(values) != 2:
            raise ValueError("malformed scheduler frontier")
        return [integer(v) for v in values]
    before = frontier(e["before"])
    pos = integer(e["position"])
    raw, out = e["generated"], e["emitted"]
    for t in raw+out:
        integer(t)
    if out != raw[:len(out)] or e["output_tokens"] != pos+len(out):
        raise ValueError("scheduler output position/stop-trim invariant")
    for k in ("computed","placeholders","in_flight","scheduled","scheduled_drafts"):
        integer(e[k])
    if integer(e["prompt_tokens"]) < 1 or integer(e["batch_requests"])<1 or e["scheduled"] < 1 or e["scheduled_drafts"] > e["scheduled"]:
        raise ValueError("invalid verification width")
    if not isinstance(e["block_counts"],list) or not e["block_counts"]:
        raise ValueError("missing cache block group sizes")
    if e["graph_mode"] is not None:
        if not isinstance(e["graph_mode"],str) or integer(e["graph_unpadded"])<1 or integer(e["graph_padded"])<e["graph_unpadded"]:
            raise ValueError("invalid graph execution metadata")
    elif e["graph_unpadded"] is not None or e["graph_padded"] is not None:
        raise ValueError("incomplete graph metadata")
    for n in e["block_counts"]:
        integer(n)
    if len(e["block_fingerprints"]) != len(e["block_counts"]) or any(
            not isinstance(v,str) or len(v)!=64 or any(c not in "0123456789abcdef" for c in v)
            for v in e["block_fingerprints"]):
        raise ValueError("invalid request-local cache allocation fingerprints")
    if not isinstance(e["mm_ids"],list) or any(not isinstance(v,str) or not v for v in e["mm_ids"]):
        raise ValueError("invalid processed multimodal identifiers")
    if len(e["mm_layout"]) != len(e["mm_ids"]) or any(len(v)!=2 or any(type(x) is not int or x<0 for x in v) for v in e["mm_layout"]):
        raise ValueError("invalid multimodal layout")
    if type(e["stale"]) is not bool or type(e["prefix_enabled"]) is not bool:
        raise ValueError("invalid trace flags")
    spec = e["spec"]
    after = before
    if spec is not None:
        for k in ("drafted","verified","scheduled","accepted","rejected","sampled"):
            integer(spec[k])
        if type(spec["runner_reported"]) is not bool:
            raise ValueError("missing runner count provenance")
        if (spec["scheduled"] != e["scheduled_drafts"] or
            spec["accepted"] != max(len(raw)-spec["sampled"],0) or
            spec["rejected"] != spec["scheduled"]-spec["accepted"] or
            spec["accepted"] > min(spec["drafted"],spec["verified"])):
            raise ValueError("speculative draft/accept/reject invariant")
        after = frontier(spec["after"])
        expected = [v - spec["rejected"] if v > 0 and not e["stale"] else v for v in before]
        if after != expected:
            raise ValueError("speculative rollback frontier invariant")
    expected_computed = after[0] - (len(raw)-len(out) if not e["stale"] else 0)
    expected_placeholders = after[1] - (len(raw) if not e["stale"] and after[1] > 0 else 0)
    if (e["computed"],e["placeholders"]) != (expected_computed,expected_placeholders):
        raise ValueError("post-sampling committed frontier invariant")
    if out and not e["stale"] and e["in_flight"]==e["placeholders"]==0 and (
            e["computed"] != e["prompt_tokens"]+e["output_tokens"]-1):
        raise ValueError("drained decode frontier does not match committed history")
    if e["publish"] is not None and (e["stale"] or e["publish"] != e["computed"]-e["in_flight"] or e["publish"] < 0):
        raise ValueError("invalid cache publication frontier")


def check_api_metrics(row, specs, spec_width):
    """Cross-check pinned detailed per-request API counters, not pooled metrics."""
    api = (row.get("metrics") or {}).get("speculative_decoding")
    if api is None:
        return "missing_per_request_spec_metrics" if spec_width else None
    if api["num_spec_tokens"] != spec_width:
        raise ValueError("API spec width mismatch")
    if specs and any(api.get("per_step_"+k) is None for k in ("accepted","drafted","verified")):
        return "missing_detailed_per_request_spec_metrics"
    expected = dict(num_spec_steps=len(specs),
                    num_accepted_draft_tokens=sum(s["accepted"] for s in specs),
                    num_draft_tokens=sum(s["drafted"] for s in specs),
                    num_verified_draft_tokens=sum(s["verified"] for s in specs),
                    acceptance_histogram=[sum(s["accepted"]==j for s in specs) for j in range(spec_width+1)])
    if any(api.get(k) != v for k,v in expected.items()):
        raise ValueError("per-request speculative API totals disagree with scheduler")
    if any((api.get("per_step_"+k) or []) != [s[k] for s in specs] for k in ("accepted","drafted","verified")):
        raise ValueError("per-request speculative API step counters disagree with scheduler")
    return None


def join(rows, paths, spec_width, cache, graph=None):
    if not paths:
        return dict(status="NOT_EVALUATED",request_events={},reason="no scheduler logs supplied")
    all_events = read_logs(paths)
    output, reasons, errors = {}, [], []
    modes,batches={},{}
    for row in rows:
        rid = row["response_id"]
        if row["cached"] is None:
            reasons.append(dict(response_id=rid,reason="cached_token_counter_not_exposed"))
        matches = [key for key in all_events if key == rid or key.startswith((rid+"-",rid+"_"))]
        if len(matches) != 1:
            reasons.append(dict(response_id=rid,reason="missing_or_ambiguous_scheduler_request"))
            continue
        events = all_events[matches[0]]
        output[rid] = events
        try:
            observed = []
            identity = None
            for e in events:
                validate_event(e)
                if e["prompt_tokens"] != row["n"]:
                    raise ValueError("scheduler rendered prompt length mismatch")
                mm_identity = (e["mm_ids"],e["mm_layout"])
                if identity is not None and identity != mm_identity:
                    raise ValueError("processed multimodal identity changed in one request")
                identity = mm_identity
                if e["position"] != len(observed):
                    raise ValueError("non-contiguous scheduler positions")
                if e["prefix_enabled"] != (cache == "on"):
                    raise ValueError("scheduler prefix configuration mismatch")
                if e["scheduled_drafts"] > spec_width:
                    raise ValueError("scheduler draft width exceeds declared spec")
                if e["spec"] is not None and not e["spec"]["runner_reported"]:
                    reasons.append(dict(response_id=rid,reason="runner_counts_inferred_from_scheduled_width"))
                if e["stale"] or (e["scheduled_drafts"] and e["spec"] is None):
                    reasons.append(dict(response_id=rid,reason="stale_or_unobserved_verification"))
                if e["position"]>0 and e["emitted"]:
                    mode=e["graph_mode"].split(".")[-1] if e["graph_mode"] is not None else "MISSING"
                    modes[mode]=modes.get(mode,0)+1
                    batch=e["batch_requests"]
                    batches[batch]=batches.get(batch,0)+1
                    if graph=="eager" and mode not in ("NONE","MISSING"):
                        raise ValueError("observed graph execution in declared eager arm")
                observed.extend(e["emitted"])
            if observed != row["ids"]:
                reasons.append(dict(response_id=rid,reason="scheduler_output_does_not_match_API"))
            reason = check_api_metrics(row,[e["spec"] for e in events if e["spec"] is not None],spec_width)
            if reason:
                reasons.append(dict(response_id=rid,reason=reason))
        except (ValueError,KeyError,TypeError) as exc:
            errors.append(dict(response_id=rid,error=str(exc)))
    specs = [e["spec"] for events in output.values() for e in events if e.get("spec") is not None]
    if errors:
        return dict(status="FAIL",errors=errors,reasons=reasons,request_events=output,physical_cache_gate="NOT_EVALUATED")
    if graph is not None and (modes.get("MISSING") or not modes.get("FULL" if graph=="decode" else "NONE")):
        reasons.append(dict(reason="missing_declared_recurrent_graph_coverage"))
    # Missing real rejections means the rollback route was not exercised.
    if spec_width and not any(s["rejected"] > 0 for s in specs):
        reasons.append(dict(reason="no_observed_speculative_rejection"))
    if spec_width and not any(s["accepted"] > 0 for s in specs):
        reasons.append(dict(reason="no_observed_speculative_acceptance"))
    widths,accept_reject={},{}
    for s in specs:
        w=s["verified"]; widths[w]=widths.get(w,0)+1
        k=f'{s["accepted"]}/{s["rejected"]}';accept_reject[k]=accept_reject.get(k,0)+1
    return dict(status="FAIL" if errors else "INCONCLUSIVE" if reasons else "OBSERVED_SCHEDULER_INVARIANTS_PASS",
                verified_width_histogram=widths,accept_reject_histogram=accept_reject,
                reasons=reasons,errors=errors,verified_steps=len(specs),
                rejected=sum(s["rejected"] for s in specs),accepted=sum(s["accepted"] for s in specs),
                request_events=output,recurrent_graph_modes=modes,recurrent_batch_sizes=batches,physical_cache_gate="NOT_EVALUATED")


def at_position(events, position):
    # A multi-token verify step may contain the divergent token; also retain
    # the immediately preceding step (where a previous rejection may matter).
    previous = None
    for e in events:
        if e["position"] <= position < e["position"]+len(e["emitted"]):
            return dict(containing_step=e, preceding_step=previous)
        previous = e
    return None


def annotate(report, traces):
    events = {}
    for trace in traces:
        if trace["status"] != "FAIL":
            events.update(trace["request_events"])
    for case in report["cases"].values():
        for phase in case.values():
            for key in ("stock_aa","stock_candidate_ab","candidate_bb"):
                for diff in phase[key]["first_differences"]:
                    for side in ("left","right"):
                        diff[side+"_scheduler"] = at_position(events.get(diff[side+"_response_id"],[]),
                                                               diff["position"])
