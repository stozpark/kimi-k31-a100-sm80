#!/usr/bin/env python3
"""8-GPU component gate, no checkpoint. Run in the patched vLLM container.

Compares exact live FP32 scores, stock A/A and candidate ordered top-k,
eager and graph replay. Strict ordered gate remains the default.
--exact-set explicitly qualifies the component by bitwise scores, exact
cutoff, selected set, graph replay and candidate TP-rank agreement. Stock
order-only differences are reported, not failures under that policy.
--diagnose-order still always exits nonzero. Full-model quality is separate.
"""
import argparse
import os
import statistics

import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel, get_tp_group,
    graph_capture, destroy_model_parallel, destroy_distributed_environment,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_tp_indexer import (
    context_score, join_context_scores, row_ends, score_row, sharded_topk,
)
from vllm.v1.worker.workspace import init_workspace_manager


def run(tp, length, rows, mode, layout, repeats, ties=False,
        diagnose_order=False, exact_set=False, check_mla=False, mla_heads=16,
        aa_repeats=2, context_cap=None, page_size=64, page_stride_extra=0):
    device = torch.device("cuda", torch.cuda.current_device())
    page, dim, heads, k = page_size, 128, 32, 2048
    cap = context_cap if context_cap is not None else length
    pages = (length + page - 1) // page
    order_failures = []
    # Same pseudorandom tensors on every rank, physical page order scrambled.
    torch.manual_seed(2027)
    b, n = (1, rows) if layout != "flat" else (rows, 1)
    q = torch.randn(b, n, heads, dim, device=device).to(torch.float8_e4m3fn)
    keys = torch.randn(pages, page, dim, device=device).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, page, device=device, dtype=torch.float32) + .1
    payload = page * (dim + 4)
    raw = torch.empty((pages, payload + page_stride_extra),
                      device=device, dtype=torch.uint8)
    packed = raw[:, :payload]
    packed[:, :page*dim].copy_(keys.view(torch.uint8).reshape(pages, -1))
    packed[:, page*dim:].copy_(scales.view(torch.uint8).reshape(pages, -1))
    # Match the runtime's 4D cache view, including an optional non-contiguous
    # physical page stride as used by packed DSA cache allocations.
    cache = packed.view(pages, page, 1, dim+4)
    del keys, scales
    table = torch.full((1, (cap + page - 1) // page), -1,
                       device=device, dtype=torch.int32)
    table[0, :pages].copy_(torch.randperm(pages, device=device, dtype=torch.int32))
    weights = torch.rand(rows, heads, device=device, dtype=torch.float32)
    if ties:
        weights.zero_()
    if layout == "native1d":
        lens = torch.full((1,), length, device=device, dtype=torch.int32)
        indices = None
    elif layout == "native2d":
        lens = (length - torch.arange(rows-1, -1, -1, device=device,
                                      dtype=torch.int32)).reshape(1, rows)
        indices = None
    else:
        lens = (length - torch.arange(rows-1, -1, -1, device=device,
                                      dtype=torch.int32)).reshape(rows, 1)
        indices = torch.zeros(rows, device=device, dtype=torch.int32)
    topk = get_indexer_topk("auto")

    # Match FULL_DECODE_ONLY capture: kernel shape/upper bound are static,
    # actual live lengths are device metadata. Using cap also tests the
    # persistent_topk launch/fallback geometry when cap >> actual length.
    def stock():
        result = torch.full((rows, k), -1, device=device, dtype=torch.int32)
        logits = score(q, cache, weights, lens, table, cap, indices)
        topk(logits, lens, n, result, k, cap)
        return result

    def candidate():
        result = torch.full((rows, k), -1, device=device, dtype=torch.int32)
        assert sharded_topk(mode, q, cache, weights, lens, table, cap,
                            indices, result, "auto", cap, tp)
        return result

    def check_scores(label):
        ref = score(q, cache, weights, lens, table, cap, indices)
        live = torch.arange(cap, device=device)[None,:] < row_ends(lens,b,n)[:,None]
        lhs = rhs = None
        if mode == "context":
            local = context_score(q, cache, weights, lens, table, cap,
                                  indices, tp.rank_in_group, tp.world_size)
            actual = join_context_scores(tp.all_gather(local, dim=0),
                                         rows, tp.world_size, cap)
            lhs, rhs = ref[live], actual[live]
        elif tp.rank_in_group < rows:
            row = tp.rank_in_group
            if mode == "rows":
                full = torch.empty_like(ref)
                actual = score_row(q, cache, weights, lens, table, cap,
                                   indices, row, out=full[row:row+1])
            else:
                actual = score_row(q, cache, weights, lens, table, cap, indices, row)
            lhs, rhs = ref[row,live[row]], actual[0,live[row]]
        # Bitwise, not just rtol=atol=0 (distinguishes signed zero).
        equal = True
        if lhs is not None:
            equal = (not bool(torch.isnan(lhs).any()) and
                     not bool(torch.isnan(rhs).any()) and
                     torch.equal(lhs.contiguous().view(torch.int32),
                                 rhs.contiguous().view(torch.int32)))
        status = torch.tensor(int(equal), device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if tp.rank_in_group == 0:
            print(dict(check=label, fp32_bits_equal=bool(status),
                       length=length, context_cap=cap, rows=rows, layout=layout),
                  flush=True)
        if not bool(status):
            raise AssertionError(f"{label}: score mismatch; DO NOT DEPLOY")

    def check_ids(expected, actual, label, require_order=False):
        equal_set = torch.equal(expected.sort(dim=-1).values, actual.sort(dim=-1).values)
        equal_order = torch.equal(expected, actual)
        status = torch.tensor([int(equal_set), int(equal_order)], device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if tp.rank_in_group == 0:
            print(dict(check=label, mode=mode, length=length, context_cap=cap,
                       rows=rows, layout=layout, ties=ties,
                       set_equal=bool(status[0]), ordered_equal=bool(status[1]),
                       diagnostic_only=diagnose_order), flush=True)
        if not bool(status[0]):
            raise AssertionError(f"{label}: top-k set differs; DO NOT DEPLOY")
        if not bool(status[1]):
            order_failures.append(label)
            if require_order or not (diagnose_order or exact_set):
                raise AssertionError(f"{label}: ordered top-k differs; DO NOT DEPLOY")

    def check_rank_ids(ids, label, require_order=False):
        gathered = tp.all_gather(ids.contiguous(), dim=0).reshape(tp.world_size, rows, k)
        check_ids(gathered[0], ids, label, require_order=require_order)

    def check_exact_cutoff(ids, label):
        # Independent score-multiset check. torch.topk is a diagnostic oracle
        # only: it is not the candidate backend and is never timed.
        logits = score(q, cache, weights, lens, table, cap, indices)
        ends = row_ends(lens,b,n).clamp(max=cap)
        live = torch.arange(cap, device=device)[None,:] < ends[:,None]
        masked = logits.masked_fill(~live, float("-inf"))
        valid = ids >= 0
        expected_count = ends.clamp(max=k)
        in_range = ((~valid) | (ids < ends[:,None])) & (ids >= -1)
        safe = ids.clamp(min=0, max=cap-1).to(torch.int64)
        selected = masked.gather(1, safe).masked_fill(~valid, float("-inf"))
        ordered_ids = ids.sort(dim=-1).values
        duplicates = ((ordered_ids[:,1:] == ordered_ids[:,:-1])
                      & (ordered_ids[:,1:] >= 0))
        expected = masked.topk(k, dim=-1, sorted=True).values
        ok = (bool(in_range.all()) and
              torch.equal(valid.sum(dim=-1), expected_count.to(torch.int64)) and
              not bool(duplicates.any()) and
              torch.equal(selected.sort(dim=-1, descending=True).values, expected))
        status = torch.tensor(int(ok), device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if tp.rank_in_group == 0:
            print(dict(check=label, exact_cutoff=bool(status), length=length,
                       context_cap=cap, rows=rows, layout=layout), flush=True)
        if not bool(status):
            raise AssertionError(f"{label}: invalid exact top-k; DO NOT DEPLOY")

    def compare_mla(a, aa, candidate_ids):
        """Synthetic downstream production sparse-MLA order sensitivity.
        Not a model/logit equivalence certificate. Use identical physical KV
        content for each logical id, and a common canonical order as control.
        """
        from vllm.v1.attention.ops.triton_mla_sparse import triton_mla_sparse_fwd
        union = torch.unique(torch.cat((a.flatten(), aa.flatten(),
                                        candidate_ids.flatten())))
        union = union[union >= 0].contiguous()
        gen = torch.Generator(device=device).manual_seed(1701 + tp.rank_in_group)
        kv = torch.randn(union.numel(), 576, device=device,
                         dtype=torch.bfloat16, generator=gen)
        query = torch.randn(rows, mla_heads, 576, device=device,
                            dtype=torch.bfloat16, generator=gen)

        def attention(ids):
            compact = torch.searchsorted(union, ids.contiguous()).to(torch.int32)
            compact.masked_fill_(ids < 0, -1)
            return triton_mla_sparse_fwd(query, kv, compact, 576**-0.5,
                                         kv_lora_rank=512, return_lse=True)

        ref, lse = attention(a)
        rerun, lse_aa = attention(aa)
        actual, lse_ab = attention(candidate_ids)
        canonical, _ = attention(a.sort(dim=-1).values)
        canonical_ab, _ = attention(candidate_ids.sort(dim=-1).values)
        # The equal-set control removes ordering as a confound. Numerical
        # tolerances match the upstream BF16 sparse MLA reference test,
        # rather than claiming bitwise equivalence of different permutations.
        ok = (bool(torch.isfinite(ref).all()) and
              bool(torch.isfinite(actual).all()) and
              torch.equal(canonical, canonical_ab) and
              torch.allclose(ref, actual, rtol=2e-2, atol=2e-2) and
              torch.allclose(lse, lse_ab, rtol=1e-2, atol=1e-2))
        metrics = torch.tensor([
            (ref.float()-rerun.float()).abs().max().item(),
            (ref.float()-actual.float()).abs().max().item(),
            (lse-lse_aa).abs().max().item(),
            (lse-lse_ab).abs().max().item()], device=device)
        status = torch.tensor(int(ok), device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if tp.rank_in_group == 0:
            print(dict(check="synthetic_sparse_mla", ok=bool(status),
                       aa_max_abs=metrics[0].item(), ab_max_abs=metrics[1].item(),
                       aa_lse_abs=metrics[2].item(), ab_lse_abs=metrics[3].item(),
                       heads=mla_heads), flush=True)
        if not bool(status):
            raise AssertionError("synthetic sparse MLA parity failed; DO NOT DEPLOY")

    qualify_set = diagnose_order or exact_set
    check_scores("fp32_scores")
    a = stock()
    if qualify_set:
        check_exact_cutoff(a, "stock_exact_cutoff")
        check_rank_ids(a, "stock_rank_agreement")
    aa = a
    for _ in range(aa_repeats - 1):
        aa = stock()
        check_ids(a, aa, "stock_AA")
    c = candidate()
    if qualify_set:
        check_exact_cutoff(c, "candidate_exact_cutoff")
        check_rank_ids(c, "candidate_rank_agreement", require_order=(mode != "context"))
    check_ids(a, c, "candidate_eager")
    if check_mla:
        compare_mla(a, aa, c)
    torch.cuda.synchronize()
    with graph_capture(device) as ctx:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=ctx.stream):
            captured = candidate()
    graph.replay()
    if qualify_set:
        check_exact_cutoff(captured, "candidate_graph_exact_cutoff")
        check_rank_ids(captured, "candidate_graph_rank_agreement", require_order=(mode != "context"))
    check_ids(stock(), captured, "candidate_graph")
    # Replays must use new context/page metadata without rebuilding graphs.
    saved_lens, saved_table = lens.clone(), table.clone()
    lens.sub_(31).clamp_(min=0)
    table[:, :pages].copy_(table[:, :pages].flip(-1))
    if pages > 2:
        table[0, 1] = -1
    graph.replay()
    check_scores("fp32_changed_pages")
    if qualify_set:
        check_exact_cutoff(captured, "candidate_changed_pages_exact_cutoff")
        check_rank_ids(captured, "candidate_changed_pages_rank_agreement",
                       require_order=(mode != "context"))
    check_ids(stock(), captured, "candidate_changed_pages_graph")
    # Restore original metadata before performance measurement.
    lens.copy_(saved_lens)
    table.copy_(saved_table)
    if cap == length and length > 32768:
        # Capture on a short live context using the real configured cap,
        # then replay against the long context. This catches frozen length
        # decisions that a same-length graph test cannot detect.
        lens.copy_((saved_lens - (length - 32768)).clamp_min(0))
        torch.cuda.synchronize()
        candidate()  # warm up the short path before capturing
        with graph_capture(device) as ctx:
            growth_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(growth_graph, stream=ctx.stream):
                grown = candidate()
        lens.copy_(saved_lens)
        growth_graph.replay()
        check_ids(stock(), grown, "candidate_short_capture_long_replay")
        if qualify_set:
            check_exact_cutoff(grown, "candidate_growth_exact_cutoff")
            check_rank_ids(grown, "candidate_growth_rank_agreement",
                           require_order=(mode != "context"))
    if ties:
        return order_failures

    # Full component graph timing includes scorer, selection and TP communication.
    def timed(fn):
        with graph_capture(device) as ctx:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=ctx.stream):
                result = fn()
        g.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            dist.barrier()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / repeats)
        worst = torch.tensor(statistics.median(samples), device=device)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        return worst.item()

    t0, t1 = timed(stock), timed(candidate)
    if tp.rank_in_group == 0:
        print(dict(mode=mode, length=length, context_cap=cap, rows=rows, layout=layout,
                   diagnostic_only=diagnose_order, order_failures=order_failures,
                   stock_us=t0, candidate_us=t1, speedup=t0/t1,
                   projected_cycle_delta_ms=24*(t0-t1)/1000), flush=True)
    return order_failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["rows","rows-compact","context"], required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 262144, 1048576])
    p.add_argument("--rows", type=int, nargs="+", default=[5])
    p.add_argument("--layouts", nargs="+", choices=["native1d","native2d","flat"],
                   default=["native2d","flat"])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--ties", action="store_true", help="include zero-score cutoff ties")
    p.add_argument("--diagnose-order", action="store_true",
                   help="measure order-only failures; always exit nonzero, never qualify")
    p.add_argument("--exact-set", action="store_true",
                   help="explicit exact-set component policy; never final deployment approval")
    p.add_argument("--check-mla", action="store_true", help="synthetic downstream sparse MLA check")
    p.add_argument("--mla-heads", type=int, default=16)
    p.add_argument("--page-stride-extra", type=int, default=0,
                   help="extra bytes between physical indexer pages, for packed cache testing")
    p.add_argument("--aa-repeats", type=int, default=2)
    p.add_argument("--context-cap", type=int,
                   help="fixed configured max_model_len across all actual lengths")
    p.add_argument("--page-size", type=int, default=64)
    a = p.parse_args()
    if (min(a.lengths) < 2048 or not all(1 <= r <= 8 for r in a.rows)
            or a.aa_repeats < 2 or a.repeats < 1 or a.page_size < 1
            or a.mla_heads < 1 or a.page_stride_extra < 0 or a.page_stride_extra % 4
            or (a.context_cap is not None and a.context_cap < max(a.lengths))
            or (a.exact_set and a.diagnose_order)
            or (a.mode in ("rows","rows-compact") and min(a.rows) < 2)):
        p.error("invalid lengths/rows/repeats/page-size/context-cap")
    os.environ["KIMI_SM80_MQA_PAIR"] = "0"
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability() == (8,0)
    device = torch.device("cuda", rank)
    init_distributed_environment(world_size=8,rank=rank,local_rank=rank,
                                 distributed_init_method="env://",backend="nccl")
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=8,
                                      pipeline_model_parallel_size=1)
            init_workspace_manager(device)
            tp = get_tp_group()
            failures = []
            for length in a.lengths:
                for rows in a.rows:
                    for layout in a.layouts:
                        kwargs = dict(diagnose_order=a.diagnose_order, exact_set=a.exact_set,
                                      check_mla=a.check_mla, mla_heads=a.mla_heads,
                                      aa_repeats=a.aa_repeats, context_cap=a.context_cap,
                                      page_size=a.page_size, page_stride_extra=a.page_stride_extra)
                        failures.extend(run(tp,length,rows,a.mode,layout,a.repeats,**kwargs))
                        if a.ties:
                            failures.extend(run(tp,length,rows,a.mode,layout,a.repeats,
                                                ties=True,**kwargs))
            if rank == 0:
                if a.diagnose_order:
                    print(dict(deployment_gate="BLOCKED_DIAGNOSTIC_ONLY",
                               order_failures=failures), flush=True)
                else:
                    print(dict(component_gate="PASS_EXACT_SET" if a.exact_set else "PASS_ORDERED",
                               deployment_gate="PENDING_FULL_MODEL_QUALITY",
                               order_failures=failures), flush=True)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    return 2 if a.diagnose_order else 0

if __name__ == "__main__":
    raise SystemExit(main())
