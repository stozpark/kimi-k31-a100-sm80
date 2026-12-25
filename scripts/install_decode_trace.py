#!/usr/bin/env python3
"""Install opt-in scheduler diagnostics on the exact pinned vLLM source.

No production overlay/launch defaults change. Use a disposable checkout.
"""
import argparse
import hashlib
from pathlib import Path

UPSTREAM = "a6e87997b5ae45214ec82fc8809ea1ed859579a3"
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
BLOB = "dc2bb6f2d29dc292248a61c74286c6d93d6c2089"
TRACE_SHA256 = "530f4f141be2a6fef9a115bc9379cf2ae0badbebec54eb7bac473d0a348f1a99"


def inject(raw):
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if actual != BLOB:
        raise ValueError("scheduler is not the exact pinned upstream blob")
    text = raw.decode()
    def insert(marker, addition):
        nonlocal text
        if text.count(marker) != 1:
            raise ValueError("scheduler trace anchor is not unique")
        text = text.replace(marker, addition+marker)
    insert("from collections import defaultdict, deque\n",
           "import hashlib as _sm80_trace_hashlib\nimport json as _sm80_trace_json\nimport os as _sm80_trace_os\n")
    insert("            if (not output_is_stale and request.num_output_placeholder_steps > 0) and (\n",
           """            _sm80_trace = _sm80_trace_os.getenv("KIMI_SM80_DECODE_TRACE") == "1"
            if _sm80_trace:
                _sm80_before = (request.num_computed_tokens, request.num_output_placeholders)
                _sm80_pos = request.num_output_tokens
                _sm80_generated = list(generated_token_ids)
                _sm80_spec = None
                _sm80_publish = None
""")
    insert("                spec_decoding_stats = self.make_spec_decoding_stats(\n",
           """                if _sm80_trace:
                    _sm80_spec = dict(drafted=int(num_draft_tokens), verified=int(num_verified),
                        scheduled=len(scheduled_spec_token_ids), accepted=int(num_accepted),
                        rejected=int(num_rejected), sampled=int(num_sampled),
                        runner_reported=num_drafted_tokens_per_req is not None,
                        after=[request.num_computed_tokens, request.num_output_placeholders])
""")
    insert("                    self.kv_cache_manager.cache_blocks(\n",
           """                    if _sm80_trace:
                        _sm80_publish = request.num_computed_tokens - request.num_in_flight_tokens
""")
    insert("            if new_token_ids and not self.structured_output_manager.accept_tokens(\n",
           """            if _sm80_trace and (generated_token_ids or scheduled_spec_token_ids or output_is_stale):
                _sm80_blocks = self.kv_cache_manager.get_block_ids(req_id)
                logger.info("SM80_DECODE_TRACE %s", _sm80_trace_json.dumps(dict(
                    schema=1, request_id=req_id, position=_sm80_pos,
                    generated=_sm80_generated, emitted=list(new_token_ids),
                    scheduled=int(num_tokens_scheduled), spec=_sm80_spec,
                    batch_requests=len(num_scheduled_tokens),
                    graph_mode=cudagraph_stats.runtime_mode if cudagraph_stats is not None else None,
                    graph_unpadded=cudagraph_stats.num_unpadded_tokens if cudagraph_stats is not None else None,
                    graph_padded=cudagraph_stats.num_padded_tokens if cudagraph_stats is not None else None,
                    scheduled_drafts=len(scheduled_spec_token_ids or []), publish=_sm80_publish,
                    stale=output_is_stale, before=list(_sm80_before),
                    computed=request.num_computed_tokens,
                    placeholders=request.num_output_placeholders,
                    in_flight=request.num_in_flight_tokens,
                    output_tokens=request.num_output_tokens, prompt_tokens=request.num_prompt_tokens,
                    block_counts=[len(g) for g in _sm80_blocks],
                    block_fingerprints=[_sm80_trace_hashlib.sha256(
                        _sm80_trace_json.dumps(list(g), separators=(",", ":")).encode()).hexdigest()
                        for g in _sm80_blocks],
                    mm_ids=[str(f.identifier) for f in request.mm_features],
                    mm_layout=[[f.mm_position.offset, f.mm_position.length] for f in request.mm_features],
                    prefix_enabled=self.cache_config.enable_prefix_caching)))
""")
    compile(text,SCHEDULER,"exec")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("--apply",action="store_true")
    a = p.parse_args()
    path = a.checkout/SCHEDULER
    try:
        result = inject(path.read_bytes())
        if hashlib.sha256(result.encode()).hexdigest() != TRACE_SHA256:
            raise ValueError("injected source does not match the reviewed diagnostic patch")
    except (OSError,ValueError) as e:
        p.error(str(e))
    if a.apply:
        path.write_text(result)
    print("Installed" if a.apply else "Validated", "pinned opt-in scheduler trace")


if __name__ == "__main__":
    main()
