#!/usr/bin/env python3
"""8-GPU component gate, no checkpoint. Run in the patched vLLM container.

Compares exact live FP32 scores, stock A/A and candidate ordered top-k,
eager and graph replay. Fails closed on any ordered mismatch (including
stock nondeterminism). Benchmark only after all checks for that case pass.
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
from vllm.model_executor.layers.indexer_topk import get_indexer_topk, RADIX_TOPK_WORKSPACE_SIZE
from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton as score
from vllm.v1.attention.ops.sm80_tp_indexer import (
    context_score, join_context_scores, row_ends, score_row, sharded_topk,
)
from vllm.v1.worker.workspace import init_workspace_manager


def run(tp, length, rows, mode, layout, repeats, ties=False):
    device = torch.device("cuda", torch.cuda.current_device())
    page, dim, heads, k = 64, 128, 32, 2048
    pages = (length + page - 1) // page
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
    table = torch.randperm(pages, device=device, dtype=torch.int32).reshape(1, -1)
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
        logits = score(q, cache, weights, lens, table, length, indices)
        topk(logits, lens, n, result, k, length)
        return result

    def candidate():
        result = torch.full((rows, k), -1, device=device, dtype=torch.int32)
        assert sharded_topk(mode, q, cache, weights, lens, table, length,
                            indices, result, "auto", length, tp)
        return result

    def check_scores():
        ref = score(q, cache, weights, lens, table, length, indices)
        live = torch.arange(length, device=device)[None,:] < row_ends(lens,b,n)[:,None]
        if mode == "context":
            local = context_score(q, cache, weights, lens, table, length,
                                  indices, tp.rank_in_group, tp.world_size)
            actual = join_context_scores(tp.all_gather(local, dim=0),
                                         rows, tp.world_size, length)
            torch.testing.assert_close(ref[live], actual[live], rtol=0, atol=0)
        elif tp.rank_in_group < rows:
            row = tp.rank_in_group
            actual = score_row(q, cache, weights, lens, table, length, indices, row)
            torch.testing.assert_close(ref[row,live[row]], actual[0,live[row]], rtol=0, atol=0)

    def check_ids(expected, actual, label):
        equal_set = torch.equal(expected.sort(dim=-1).values, actual.sort(dim=-1).values)
        equal_order = torch.equal(expected, actual)
        status = torch.tensor([int(equal_set), int(equal_order)], device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if tp.rank_in_group == 0:
            print(dict(check=label, mode=mode, length=length, rows=rows, layout=layout,
                       ties=ties, set_equal=bool(status[0]), ordered_equal=bool(status[1])),
                  flush=True)
        if not bool(status[1]):
            raise AssertionError(f"{label}: ordered top-k differs; DO NOT DEPLOY")

    check_scores()
    a = stock()
    check_ids(a, stock(), "stock_AA")
    check_ids(a, candidate(), "candidate_eager")
    torch.cuda.synchronize()
    with graph_capture(device) as ctx:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=ctx.stream):
            captured = candidate()
    graph.replay()
    check_ids(stock(), captured, "candidate_graph")
    # Replays must use new context/page metadata without rebuilding graphs.
    lens.sub_(31).clamp_(min=0)
    table.copy_(table.flip(-1))
    if pages > 2:
        table[0, 1] = -1
    graph.replay()
    check_scores()
    check_ids(stock(), captured, "candidate_changed_pages_graph")
    if ties:
        return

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
        print(dict(mode=mode, length=length, rows=rows, layout=layout,
                   stock_us=t0, candidate_us=t1, speedup=t0/t1,
                   projected_cycle_delta_ms=24*(t0-t1)/1000), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["rows","context"], required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 262144, 1048576])
    p.add_argument("--rows", type=int, nargs="+", default=[5])
    p.add_argument("--layouts", nargs="+", choices=["native1d","native2d","flat"],
                   default=["native2d","flat"])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--ties", action="store_true", help="include zero-score cutoff ties")
    a = p.parse_args()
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
            for length in a.lengths:
                for rows in a.rows:
                    if a.mode == "rows" and rows == 1:
                        continue
                    for layout in a.layouts:
                        run(tp,length,rows,a.mode,layout,a.repeats)
                        if a.ties:
                            run(tp,length,rows,a.mode,layout,a.repeats,ties=True)
            if rank == 0:
                print("Component checks passed; full-model quality remains required.")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()

if __name__ == "__main__":
    main()
