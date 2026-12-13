#!/usr/bin/env python3
"""Distributed synthetic parity test on the actual SM80 TP/PP topology.

Run with torchrun, eight ranks per node, inside the patched CUDA 13 image.
Tests transport and persistent graph-input addresses, not model correctness
or graph capture of inter-node communication.
"""
import argparse
import os
import sys
import time
import json
from pathlib import Path
from datetime import timedelta
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from pp_transport_evidence import arm_order, summarize_roundtrips, wire_schema


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp", type=int, choices=(8, 16), required=True)
    p.add_argument("--pp", type=int, choices=(2, 3, 4), required=True)
    p.add_argument("--max-rows", type=int, choices=range(1, 9), default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--mode", choices=("direct", "packed", "graph", "both", "all"), default="both")
    p.add_argument("--fused-pack", action="store_true", help="test optional Triton pack/unpack in packed/graph modes")
    p.add_argument("--bench-iters", type=int, default=0, help="optional sequential PP-only round-trip timing per mode")
    p.add_argument("--bench-repeats", type=int, default=4,
                   help="four repeats balance the order of all four transport/broadcast arms")
    p.add_argument("--spec-width", type=int, choices=range(1,8), default=4)
    p.add_argument("--model-schema", action="store_true",
                   help="omit artificial odd field; requires explicit measured receiver dimensions")
    p.add_argument("--hidden-size", type=int, help="set real model hidden width for performance probe (synthetic default 128)")
    p.add_argument("--residual-blocks", type=int, nargs="+", help="real residual block count at each receiving stage")
    p.add_argument("--aux-counts", type=int, nargs="+", help="real upstream aux count at each receiving stage")
    p.add_argument("--out", type=Path, help="rank0 JSON report")
    p.add_argument("--graph", action="store_true",
                   help="replay a local CUDA graph reading the persistent receive buffer")
    a = p.parse_args()
    rank, local, world = (int(os.environ[k]) for k in
                          ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != a.tp * a.pp or a.rounds < 1:
        p.error("require world=TP*PP and positive rounds")
    if a.model_schema and any(v is None for v in (a.hidden_size,a.residual_blocks,a.aux_counts)):
        p.error("--model-schema requires explicit --hidden-size, --residual-blocks and --aux-counts")
    if a.hidden_size is None:
        a.hidden_size = 128
    if min(a.hidden_size, a.bench_repeats) < 1 or a.bench_iters < 0:
        p.error("invalid benchmark dimensions")
    if a.fused_pack and a.mode == "direct":
        p.error("fused pack is only used by packed/graph")
    residual_blocks = a.residual_blocks or list(range(2, a.pp+1))
    aux_counts = a.aux_counts or list(range(1, a.pp))
    if (len(residual_blocks) != a.pp-1 or len(aux_counts) != a.pp-1
            or min(residual_blocks) < 1 or min(aux_counts) < 0):
        p.error("provide PP-1 positive residual counts and nonnegative aux counts")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("SM80 GPU required")

    from vllm.distributed.parallel_state import (
        init_distributed_environment, initialize_model_parallel,
        destroy_model_parallel, destroy_distributed_environment,
        get_pp_group, get_tp_group, get_world_group,
    )
    from vllm.distributed.pp_transport.sm80_static_nccl import StaticNcclPP
    from vllm.v1.worker.gpu.pp_utils import PPHandler
    from vllm.sequence import IntermediateTensors

    init_distributed_environment(world_size=world, rank=rank, local_rank=local,
                                 backend="nccl", timeout=timedelta(minutes=5))
    from vllm.config import VllmConfig, set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=a.tp,
                                  pipeline_model_parallel_size=a.pp)
    pp, tp = get_pp_group(), get_tp_group()
    stage = pp.rank_in_group
    cpu_group = get_world_group().cpu_group

    def schema(receiver_stage, rows):
        # Different residual widths and number of DSpark auxiliary fields
        # at each PP boundary; odd int32 field exercises non-TP-split case.
        result = {
            "hidden_states": torch.empty((rows, a.hidden_size), dtype=torch.bfloat16, device=device),
            "residual": torch.empty((rows, residual_blocks[receiver_stage-1], a.hidden_size),
                                    dtype=torch.bfloat16, device=device),
        }
        if not a.model_schema:
            result["odd"] = torch.empty((rows, 3), dtype=torch.int32, device=device)
        for i in range(aux_counts[receiver_stage-1]):
            result[f"aux_hidden_states_{i}"] = torch.empty(
                (rows, a.hidden_size), dtype=torch.bfloat16, device=device)
        return result

    def values(receiver_stage, rows, step, noncontiguous=False):
        result = schema(receiver_stage, rows)
        for i, (key, tensor) in enumerate(sorted(result.items())):
            val = ((torch.arange(tensor.numel(), device=device,
                                 dtype=torch.int32) + 13 * step + i
                    + 7 * receiver_stage) % 127 - 63).reshape(tensor.shape)
            # The stock path replicates TP-split fields and sends unsplit
            # fields lane-locally. Distinguish lanes for the latter.
            if tensor.numel() % a.tp:
                val = val + tp.rank_in_group
            tensor.copy_(val)
            if noncontiguous and key == "residual":
                wide = torch.empty((*tensor.shape[:-1], tensor.shape[-1] * 2),
                                   dtype=tensor.dtype, device=device)
                view = wide[..., ::2]
                view.copy_(tensor)
                result[key] = view
        # Sender dict ordering need not equal receiver ordering.
        return dict(reversed(list(result.items())))

    cap = a.max_rows + 3
    persistent = None if pp.is_first_rank else schema(stage, cap)
    handler = PPHandler(1, a.spec_width, device)
    handler.upstream_aux_keys = tuple(
        f"aux_hidden_states_{i}" for i in range(aux_counts[stage-1] if stage else 0))
    stock_broadcast = handler.broadcasts["sampled"]
    fake_worker = NS(
        device=device, _pp_transport=None, _pp_all_gather_tensors=None,
        vllm_config=NS(scheduler_config=NS(max_num_seqs=1),
                       model_config=NS(enable_sleep_mode=False,
                                       enable_prompt_embeds=False),
                       speculative_config=NS(enable_adaptive_verification=False)),
        model_runner=NS(intermediate_tensors=None if persistent is None else
                        IntermediateTensors(persistent),
                        pp_handler=handler, dp_size=1, dcp_size=1,
                        pcp_manager=None, adaptive_verification=None,
                        is_encoder_decoder=False, is_pooling_model=False))
    graph = graph_out = None
    if a.graph and persistent is not None:
        source = persistent["hidden_states"]
        source.zero_()
        graph_out = torch.empty_like(source)
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            torch.mul(source, 2, out=graph_out)
        torch.cuda.current_stream().wait_stream(warm_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.mul(source, 2, out=graph_out)

    errors = []
    modes = (("direct", "packed", "graph") if a.mode == "all" else
             ("direct", "packed") if a.mode == "both" else (a.mode,))
    variants = [(mode, False) for mode in modes]
    if a.fused_pack:
        variants += [(mode, True) for mode in modes if mode != "direct"]
    timings = []
    try:
        for mode, fused in variants:
            handler.broadcasts["sampled"] = stock_broadcast
            transport = StaticNcclPP(fake_worker, mode, a.max_rows, True, fused)
            label = mode + ("-fused" if fused else "")
            # All legal widths (including 1 and spec4 verify=5), then prefill
            # fallback and a zero-token/cancel-like scheduler step.
            widths = list(range(1, a.max_rows + 1)) + [cap, 0, 1, a.max_rows]
            retained = []
            for step, rows in enumerate(widths * a.rounds):
                sched = NS(total_num_scheduled_tokens=rows,
                           num_scheduled_tokens={"req": rows} if rows else {})
                fast = transport.eligible(sched)
                if fast != (1 <= rows <= a.max_rows):
                    errors.append(f"{mode} step={step}: incorrect dispatch")
                if not rows:
                    # No send/receive on zero-token scheduler steps.
                    dist.barrier(group=cpu_group)
                    continue
                if not pp.is_first_rank:
                    expected = values(stage, rows, step)
                    if fast:
                        actual = transport.recv(rows).tensors
                        for key in expected:
                            if actual[key].data_ptr() != persistent[key].data_ptr():
                                errors.append(f"{mode} {step}: non-persistent receive {key}")
                    else:
                        actual = pp.recv_tensor_dict(all_gather_group=tp)
                        for key, tensor in actual.items():
                            persistent[key][:rows].copy_(tensor)
                    if set(actual) != set(expected):
                        errors.append(f"{mode} {step}: tensor keys differ")
                    for key in expected:
                        if key in actual and not torch.equal(actual[key], expected[key]):
                            errors.append(f"{mode} {step}: mismatch {key}")
                    if graph is not None:
                        graph.replay()
                        if not torch.equal(graph_out[:rows], expected["hidden_states"] * 2):
                            errors.append(f"{mode} {step}: graph input mismatch")
                handles = []
                if not pp.is_last_rank:
                    outgoing = values(stage + 1, rows, step,
                                      noncontiguous=fast and step % 2 == 0)
                    if fast:
                        handles = transport.send(outgoing, rows)
                    else:
                        handles = pp.isend_tensor_dict(outgoing, all_gather_group=tp)
                for h in handles:
                    h.wait()

                # Exercise packed result broadcast separately on its own stream.
                # Keep old views live to catch overwrite across iterations.
                sample_len = 1 if step % 2 == 0 else a.spec_width+1
                expected_sample = torch.arange(sample_len, dtype=torch.int64,
                                               device=device)[None, :] - step
                expected_counts = torch.tensor([[1], [step]], dtype=torch.int32,
                                               device=device)
                main_stream = torch.cuda.current_stream()
                side = handler.broadcast_stream
                with torch.cuda.stream(side):
                    side.wait_stream(main_stream)
                    if pp.is_last_rank:
                        handler.broadcasts["sampled"].send(
                            {"tokens": expected_sample, "counts": expected_counts})
                    else:
                        received = handler.broadcasts["sampled"].recv(
                            {"tokens": (1, sample_len), "counts": (2, 1)})
                main_stream.wait_stream(side)
                if not pp.is_last_rank:
                    retained.append((received, expected_sample, expected_counts))
                    for actual, tokens, counts in retained[-a.pp-2:]:
                        if not (torch.equal(actual["tokens"], tokens) and
                                torch.equal(actual["counts"], counts)):
                            errors.append(f"{mode} {step}: sampled broadcast mismatch")
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
            # Factorial timing, not a production critical path. Every arm
            # has the same completion dependency and graph-input ownership.
            if a.bench_iters:
                packed_broadcast = handler.broadcasts["sampled"]

                def probe(arm, rows):
                    stock = arm.startswith("stock-")
                    bcast = packed_broadcast if arm.endswith("-packed") else stock_broadcast
                    outgoing = None if pp.is_last_rank else values(stage+1, rows, 0)
                    sample_len = 1 if rows == 1 else a.spec_width+1
                    token = torch.zeros((1, sample_len), dtype=torch.int64, device=device)
                    count = torch.zeros((2, 1), dtype=torch.int32, device=device)
                    # Same separate draft broadcast in all four synthetic
                    # arms; actual serving may omit it on some steps.
                    drafts = torch.zeros((1,a.spec_width),dtype=torch.int64,device=device)
                    draft_bcast = handler.broadcasts["drafts"]
                    expected = None if pp.is_first_rank else values(stage, rows, 0)

                    def iteration(check=False):
                        if not pp.is_first_rank:
                            if stock:
                                received = pp.recv_tensor_dict(all_gather_group=tp)
                                # Mirror the pinned model runner's graph-input
                                # copy, which was absent from the old timing.
                                for key, dest in persistent.items():
                                    t = received[key][:rows]
                                    if t.data_ptr() != dest.data_ptr():
                                        dest[:t.shape[0]].copy_(t)
                            else:
                                transport.recv(rows).tensors
                            if check:
                                for key, dest in persistent.items():
                                    if not torch.equal(dest[:rows], expected[key]):
                                        errors.append(f"{label}/{arm}: graph-input mismatch {key}")
                        if not pp.is_last_rank:
                            work = (pp.isend_tensor_dict(outgoing, all_gather_group=tp)[1:]
                                    if stock else transport.send(outgoing, rows))
                            for handle in work:
                                handle.wait()
                        if pp.is_last_rank:
                            bcast.send({"tokens": token, "counts": count})
                            draft_bcast.send({"drafts": drafts})
                        else:
                            sampled = bcast.recv({"tokens": tuple(token.shape), "counts": tuple(count.shape)})
                            proposed = draft_bcast.recv({"drafts": tuple(drafts.shape)})
                            if check and not (torch.equal(sampled["tokens"], token)
                                              and torch.equal(sampled["counts"], count)
                                              and torch.equal(proposed["drafts"], drafts)):
                                errors.append(f"{label}/{arm}: sampled/draft broadcast mismatch")

                    iteration(check=True)
                    for _ in range(10):
                        iteration()
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)
                    start = time.perf_counter()
                    for _ in range(a.bench_iters):
                        iteration()
                    torch.cuda.synchronize()
                    elapsed_ms = 1000 * (time.perf_counter() - start) / a.bench_iters
                    rank_ms = [None]*world
                    dist.all_gather_object(rank_ms, elapsed_ms, group=cpu_group)
                    return rank_ms

                for rows in sorted({1, min(a.spec_width+1, a.max_rows), a.max_rows}):
                    records = []
                    for repeat in range(a.bench_repeats):
                        for arm in arm_order(repeat):
                            records.append(dict(repeat=repeat, arm=arm, rank_ms=probe(arm, rows)))
                    summary = summarize_roundtrips(records, a.bench_repeats, world)
                    summary.update(rows=rows, mode=label,
                        sample_len=1 if rows == 1 else a.spec_width+1,
                        draft_len=a.spec_width,
                        edges=[dict(receiver_stage=n, **wire_schema(
                            rows,a.hidden_size,residual_blocks[n-1],aux_counts[n-1],
                            a.tp,odd=not a.model_schema)) for n in range(1,a.pp)])
                    timings.append(summary)
            transport.close()
            handler.broadcasts["sampled"] = stock_broadcast
            del transport
            dist.barrier(group=cpu_group)

        total_errors = torch.tensor([len(errors)], device=device, dtype=torch.int64)
        dist.all_reduce(total_errors)
        for error in errors[:10]:
            print(f"rank {rank}: {error}", flush=True)
        if total_errors.item():
            raise RuntimeError(f"static PP parity failed: {total_errors.item()} errors")
        if rank == 0:
            report = dict(status="STATIC_PP_PARITY_PASS", tp=a.tp, pp=a.pp,
                          variants=variants, graph_input_replay=a.graph,
                          hidden_size=a.hidden_size, residual_blocks=residual_blocks,
                          aux_counts=aux_counts, max_rows=a.max_rows, spec_width=a.spec_width,
                          model_schema_requested=a.model_schema,
                          timings=timings, timing_schema_version=2,
                          warning="Synthetic serial transport round trip only; no model forward/draft compute. "
                                  "All four arms include the same ordinary draft broadcast, and stock includes "
                                  "dictionary metadata and persistent graph-input copy. Broadcast is on the same "
                                  "stream in all timing arms; serving uses a side stream. Static setup remains "
                                  "allocated in its matched stock arm. Do not compare absolute latency against "
                                  "old timing schema or treat paired differences as isolated model TPOT.")
            print(json.dumps(report, indent=2), flush=True)
            if a.out:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with a.out.open("x") as f:
                    json.dump(report, f, indent=2)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
