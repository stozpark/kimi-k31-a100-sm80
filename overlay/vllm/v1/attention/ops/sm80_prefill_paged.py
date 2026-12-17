# SPDX-License-Identifier: Apache-2.0
"""Rank-local eager prefill direct-page scorer, C1 FP8 only."""
import torch


def needs_gather(skip, stale):
    """A skipped direct chunk may invalidate reuse of the old gather scratch."""
    return not skip or stale


def valid_metadata(cache, table, cu, ks, ke, width, capacity):
    """Validate the single-request logical mapping before either scorer."""
    if (cache.ndim != 3 or cache.dtype != torch.uint8 or cache.shape[2] != 132
            or cache.shape[1] <= 0 or cache.stride(-1) != 1
            or cache.stride(1) != 132 or cache.stride(0) < cache.shape[1]*132
            or cache.stride(0)%16 or cache.data_ptr()%16
            or table.ndim != 2 or table.shape[0] != 1 or table.stride(1) != 1
            or cu.shape != (2,) or ks.ndim != 1 or ke.shape != ks.shape
            or any(t.dtype != torch.int32 or t.device != cache.device
                   for t in (table,cu,ks,ke))):
        return False
    total = int(cu[1])
    if int(cu[0]) != 0 or not 0 < total <= min(width,capacity):
        raise RuntimeError("invalid single-request paged prefill cumulative lengths")
    if bool(((ks != 0) | (ke < 0) | (ke > total)).any()):
        raise RuntimeError("invalid single-request paged prefill causal bounds")
    pages = (total+cache.shape[1]-1)//cache.shape[1]
    if table.shape[1] < pages:
        raise RuntimeError("paged prefill block table too short")
    live = table[0,:pages]
    if bool(((live < 0) | (live >= cache.shape[0])).any()):
        raise RuntimeError("paged prefill invalid live physical page")
    return True


def paged_scores(q, cache, weights, lengths, table, width, *, paired=False):
    if paired:
        from vllm.v1.attention.ops.sm80_prefill_key_reuse import launch_paged_pair
        return launch_paged_pair(q, cache, weights, lengths, table, width)
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton
    rows = q.shape[0]
    # B=rows, next_n=1 avoids specializing on large variable next_n.
    # Explicit request IDs map every query to the single logical page table.
    req = torch.zeros(rows,dtype=torch.int32,device=q.device)
    return fp8_paged_mqa_logits_triton(
        q.unsqueeze(1),cache,weights,lengths.reshape(rows,1),table,width,
        req,force_unpaired=True, prefill_pair=False)


def run_chunk(mode, q, cache, weights, table, cu, ks, ke, width,
              capacity, dense_rows, out, backend, gather, *, layer_name="", row_scratch=None,
              owner_trial=False):
    """Try a whole chunk; publish only once all windows pass.

    gather() runs on shadow or first repair and returns native gathered
    FP8 keys and FP32 scales. A rejected guarded chunk returns False without
    modifying out; the caller executes the original full-chunk path.
    """
    # Paired activation is separate from the standalone paged scorer.
    if owner_trial and (mode != "guarded" or row_scratch is None):
        return False
    if row_scratch is not None and mode == "guarded" and not owner_trial:
        return False
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_mqa_logits_triton
    from vllm.v1.attention.ops.sm80_prefill_shard import certify
    from vllm.v1.attention.ops.sm80_indexer_audit import row_selection, same_bits
    from vllm.logger import init_logger

    rows = q.shape[0]
    if (mode not in ("shadow","guarded") or torch.cuda.is_current_stream_capturing()
            or not 1 <= rows <= 12288 or width < 4096 or dense_rows <= 0
            or q.shape != (rows,32,128) or q.dtype != torch.float8_e4m3fn
            or weights.shape != (rows,32) or weights.dtype != torch.float32
            or ks.shape != (rows,) or ke.shape != (rows,)
            or out.shape != (rows,2048) or out.dtype != torch.int32
            or not out.is_contiguous()
            or backend not in ("auto","persistent","per_row")
            or not all(t.device == q.device for t in (cache,weights,out))):
        return False
    if not valid_metadata(cache,table,cu,ks,ke,width,capacity):
        return False
    if row_scratch is not None:
        if (min(rows, dense_rows) < 8 or 0 < rows % dense_rows < 8
                or q.stride(-1) != 1 or not ks.is_contiguous() or not ke.is_contiguous()):
            return False
        from vllm.distributed import get_tp_group
        from vllm.v1.attention.ops.sm80_prefill_shard import run_window
        tp = get_tp_group()
        ready = False

        def ensure_kv():
            nonlocal ready
            if not ready:
                gather()  # fills the same scratch views used by stock()
                ready = True

        def owner(query, weight, ends):
            return paged_scores(query, cache, weight, ends.contiguous(), table, width, paired=True)

        staged = torch.empty_like(out)
        for lo in range(0, rows, dense_rows):
            hi = min(lo + dense_rows, rows)
            if not run_window(mode + "-rows", q[lo:hi], row_scratch, weights[lo:hi],
                              ks[lo:hi], ke[lo:hi], width, staged[lo:hi], backend, tp,
                              layer_name=layer_name, key_reuse=True, paged_owner=owner,
                              ensure_kv=ensure_kv):
                return False
        out.copy_(staged)
        if owner_trial and tp.rank_in_group == 0:
            init_logger(__name__).info_once(
                "SM80 paired paged owner committed rows=%d width=%d gathered=%s",
                rows, width, ready)
        return True
    shadow = mode == "shadow"
    kv = gather() if shadow else None
    selector = get_indexer_topk(backend)
    staged = torch.full_like(out,-1)
    rejected = 0
    for lo in range(0,rows,dense_rows):
        hi = min(lo+dense_rows,rows)
        lengths = (ke[lo:hi]-ks[lo:hi]).contiguous()
        candidate = paged_scores(q[lo:hi],cache,weights[lo:hi],lengths,table,width)
        ids = torch.full_like(out[lo:hi],-1)
        selector.forward_prefill(candidate,None,lengths,ids,2048)
        flags = certify(candidate,lengths,ids)
        if not shadow:
            if bool(flags.any()):
                return False
            staged[lo:hi].copy_(ids)
            del candidate,ids,flags
            continue

        # Stock reference uses exactly the original window geometry.
        ref = fp8_mqa_logits_triton(q[lo:hi],kv,weights[lo:hi],ks[lo:hi],ke[lo:hi],width)
        ref_ids = torch.full_like(ids,-1)
        selector.forward_prefill(ref,None,lengths,ref_ids,2048)
        live = lengths.tolist()
        bad = flags.tolist()
        stock_valid,ties = row_selection(ref,live,ref_ids)
        proposed_valid,_ = row_selection(ref,live,ids)
        score_ok = all(same_bits(candidate[i,:n],ref[i,:n]) for i,n in enumerate(live))
        accepted_ok = all(flag or (valid and not tie and
                          torch.equal(ids[i].sort().values,ref_ids[i].sort().values))
                          for i,(flag,valid,tie) in enumerate(zip(bad,proposed_valid,ties)))
        if not (score_ok and all(stock_valid) and accepted_ok):
            raise RuntimeError(f"SM80 paged prefill shadow mismatch: {layer_name}, rows {lo}:{hi}")
        rejected += sum(bad)
        staged[lo:hi].copy_(ref_ids)
        del candidate,ids,flags,ref,ref_ids
    out.copy_(staged)
    if shadow:
        init_logger(__name__).info(
            "SM80_PREFILL_PAGED_AUDIT PASS layer=%s rows=%d width=%d rejected_rows=%d "
            "guarded_chunk_fallback=%s stock_returned=True",
            layer_name,rows,width,rejected,bool(rejected))
    return True
