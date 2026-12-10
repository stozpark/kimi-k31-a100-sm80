#!/usr/bin/env python3
"""8-GPU component gate, no checkpoint. Run in the patched vLLM container.

Compares exact live FP32 scores, stock A/A and candidate ordered top-k,
eager and graph replay. Default gate fails closed on any ordered mismatch.
--diagnose-order continues through order-only mismatches for measurement;
it NEVER qualifies deployment and exits nonzero. Score or set failures
remain fatal. Diagnostic timing is not a quality qualification.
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
        diagnose_order=False, aa_repeats=2, context_cap=None, page_size=64):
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
    cache = torch.empty((pages, page, dim+4), device=device, dtype=torch.uint8)
    raw = cache.view(pages, -1)
    raw[:, :page*dim].copy_(keys.view(torch.uint8).reshape(pages, -1))
    raw[:, page*dim:].copy_(scales.view(torch.uint8).reshape(pages, -1))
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

    def stock():
        result = torch.full((rows, k), -1, device=device, dtype=torch.int32)
        logits = score(q, cache, weights, lens, table, cap, indices)
        topk(logits, lens, n, result, k, length)
        return result

    def candidate():
        result = torch.full((rows, k), -1, device=device, dtype=torch.int32)
        assert sharded_topk(mode, q, cache, weights, lens, table, cap,
                            indices, result, "auto", length, tp)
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

    def check_ids(expected, actual, label):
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
            if not diagnose_order:
                raise AssertionError(f"{label}: ordered top-k differs; DO NOT DEPLOY")

    def check_rank_ids(ids, label):
        gathered = tp.all_gather(ids.contiguous(), dim=0).reshape(tp.world_size, rows, k)
        check_ids(gathered[0], ids, label)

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

    check_scores("fp32_scores")
    a = stock()
    if diagnose_order:
        check_exact_cutoff(a, "stock_exact_cutoff")
        check_rank_ids(a, "stock_rank_agreement")
    for _ in range(aa_repeats - 1):
        check_ids(a, stock(), "stock_AA")
    c = candidate()
    if diagnose_order:
        check_exact_cutoff(c, "candidate_exact_cutoff")
        check_rank_ids(c, "candidate_rank_agreement")
    check_ids(a, c, "candidate_eager")
    torch.cuda.synchronize()
    with graph_capture(device) as ctx:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=ctx.stream):
            captured = candidate()
    graph.replay()
    check_ids(stock(), captured, "candidate_graph")
    # Replays must use new context/page metadata without rebuilding graphs.
    saved_lens, saved_table = lens.clone(), table.clone()
    lens.sub_(31).clamp_(min=0)
    table[:, :pages].copy_(table[:, :pages].flip(-1))
    if pages > 2:
        table[0, 1] = -1
    graph.replay()
    check_scores("fp32_changed_pages")
    if diagnose_order:
        check_exact_cutoff(captured, "candidate_changed_pages_exact_cutoff")
    check_ids(stock(), captured, "candidate_changed_pages_graph")
    # Restore original metadata before performance measurement.
    lens.copy_(saved_lens)
    table.copy_(saved_table)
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
    p.add_argument("--mode", choices=["rows","context"], required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 262144, 1048576])
    p.add_argument("--rows", type=int, nargs="+", default=[5])
    p.add_argument("--layouts", nargs="+", choices=["native1d","native2d","flat"],
                   default=["native2d","flat"])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--ties", action="store_true", help="include zero-score cutoff ties")
    p.add_argument("--diagnose-order", action="store_true",
                   help="measure order-only failures; always exit nonzero, never qualify")
    p.add_argument("--aa-repeats", type=int, default=2)
    p.add_argument("--context-cap", type=int,
                   help="fixed configured max_model_len across all actual lengths")
    p.add_argument("--page-size", type=int, default=64)
    a = p.parse_args()
    if (min(a.lengths) < 2048 or not all(1 <= r <= 8 for r in a.rows)
            or a.aa_repeats < 2 or a.repeats < 1 or a.page_size < 1
            or (a.context_cap is not None and a.context_cap < max(a.lengths))):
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
                    if a.mode == "rows" and rows == 1:
                        continue
                    for layout in a.layouts:
                        kwargs = dict(diagnose_order=a.diagnose_order,
                                      aa_repeats=a.aa_repeats, context_cap=a.context_cap,
                                      page_size=a.page_size)
                        failures.extend(run(tp,length,rows,a.mode,layout,a.repeats,**kwargs))
                        if a.ties:
                            failures.extend(run(tp,length,rows,a.mode,layout,a.repeats,
                                                ties=True,**kwargs))
            if rank == 0:
                if a.diagnose_order:
                    print(dict(deployment_gate="BLOCKED_DIAGNOSTIC_ONLY",
                               order_failures=failures), flush=True)
                else:
                    print("Component checks passed; full-model quality remains required.")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    return 2 if a.diagnose_order else 0

if __name__ == "__main__":
    raise SystemExit(main())
