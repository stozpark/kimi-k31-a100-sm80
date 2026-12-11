# SPDX-License-Identifier: Apache-2.0
"""Conservative C1 indexer workspace bounds and separated memory accounting."""
import json
import os


def enabled():
    return os.environ.get("KIMI_SM80_C1_INDEXER_WORKSPACE", "0") == "1"


def c1_config(config):
    pc = config.parallel_config
    return (config.scheduler_config.max_num_seqs == 1
            and pc.tensor_parallel_size == 8
            and pc.pipeline_parallel_size in (3,4)
            and pc.data_parallel_size == 1
            and pc.prefill_context_parallel_size == 1
            and pc.decode_context_parallel_size == 1
            and not pc.enable_expert_parallel)


def gather_capacity(config, stock_capacity):
    """Only tighten the indexer gather cap. No change to logits budget."""
    if not enabled():
        return stock_capacity
    if not c1_config(config):
        raise RuntimeError("tight indexer gather requires C1 TP8 PP3/4 without EP/CP")
    limit = int(config.model_config.max_model_len)
    if limit <= 0 or stock_capacity < limit:
        raise RuntimeError("invalid C1 indexer gather capacity")
    return limit


def check_chunk_extent(extent, capacity, num_reqs):
    """CPU metadata guard before creating GPU scratch views or gathering."""
    if not 0 <= extent <= capacity or not 1 <= num_reqs <= 1:
        raise RuntimeError(
            f"C1 indexer gather bound violated: rows={extent}, capacity={capacity}, "
            f"requests={num_reqs}")


def check_prefill_plan(lengths, capacity):
    # The pinned prefill metadata builder's CPU upper bounds are exact for
    # prefills, including chunked prefill. Fail before splitting invalid input.
    if len(lengths) > 1:
        raise RuntimeError("C1 indexer metadata has multiple prefill requests")
    for n in lengths:
        check_chunk_extent(int(n),capacity,1)


def graph_accounting(requested, consumed, transient, estimated_graph,
                     actual_graph, *, margin=150*1024**2):
    """Use the larger of estimate and real capture, not both at once.

    Diagnostic recommendation only: this does not allocate KV or change
    the profile result. Future runtime peaks still require qualification.
    """
    if any(type(x) is not int or x < 0 for x in
           (requested,consumed,transient,estimated_graph,actual_graph,margin)):
        raise ValueError("memory accounting requires nonnegative integer bytes")
    old_charge = consumed+transient+estimated_graph+actual_graph
    new_charge = consumed+transient+max(estimated_graph,actual_graph)
    return dict(requested_bytes=requested, consumed_bytes=consumed,
                transient_bytes=transient, graph_estimate_bytes=estimated_graph,
                graph_actual_bytes=actual_graph, graph_charged_bytes=max(estimated_graph,actual_graph),
                legacy_double_charge_bytes=min(estimated_graph,actual_graph),
                legacy_suggested_kv_bytes=max(0,requested-old_charge-margin),
                diagnostic_suggested_kv_bytes=max(0,requested-new_charge-margin),
                margin_bytes=margin)


def report_worker(worker, phase, **extra):
    """Read-only allocator snapshot; never trim or resize live storage."""
    if os.environ.get("KIMI_SM80_MEMORY_REPORT", "0") != "1":
        return
    import torch
    from vllm.logger import init_logger
    from vllm.v1.worker.workspace import current_workspace_manager
    from vllm.distributed import get_pp_group,get_tp_group
    manager = current_workspace_manager()
    # Shared scratch per lane, not the sum of overlapping logical views.
    # Persistent resources are not enumerated (may alias or be non-tensors).
    scratch = [manager._workspace_size_bytes(t) for t in manager._current_workspaces]
    free,total = torch.cuda.mem_get_info(worker.device)
    cfg = worker.vllm_config
    report = dict(schema=1,phase=phase,rank=worker.rank,
                  stage=get_pp_group().rank_in_group,tp_rank=get_tp_group().rank_in_group,
                  tp=get_tp_group().world_size,pp=get_pp_group().world_size,
                  max_model_len=int(cfg.model_config.max_model_len),
                  batch_tokens=int(cfg.scheduler_config.max_num_batched_tokens),
                  max_num_seqs=int(cfg.scheduler_config.max_num_seqs),
                  spec_tokens=int(cfg.num_speculative_tokens),
                  enforce_eager=bool(cfg.model_config.enforce_eager),
                  free_bytes=int(free),total_bytes=int(total),
                  allocated_bytes=torch.cuda.memory_allocated(worker.device),
                  reserved_bytes=torch.cuda.memory_reserved(worker.device),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(worker.device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(worker.device),
                  scratch_lane_bytes=scratch,workspace_locked=manager.is_locked(),
                  c1_indexer_workspace=enabled(),**extra)
    init_logger(__name__).info("SM80_MEMORY_REPORT %s",json.dumps(report,sort_keys=True))
