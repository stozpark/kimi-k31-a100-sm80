"""CPU-only startup checks with a simulated homogeneous SM80 world."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


def gather(out, value, group):
    out[:] = [value] * len(out)


def check(model="kimi_k31", plan="off", report=False, eager=True,
          shard=False, layers=93, seqs=1, integrated=False, graph='decode', reuse=None):
    pc = NS(tensor_parallel_size=8, pipeline_parallel_size=4,
            data_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=False)
    cfg = NS(parallel_config=pc, scheduler_config=NS(max_num_seqs=seqs),
             model_config=NS(enforce_eager=eager, hf_config=NS(model_type=model),
                             hf_text_config=NS(num_hidden_layers=layers)))
    cfg.compilation_config = NS(cudagraph_mode=graph)
    env = dict(KIMI_SM80_KDA_PREFILL_PLAN=plan,
               KIMI_SM80_KDA_INTEGRATED=str(int(integrated)),
               KIMI_SM80_MEMORY_REPORT=str(int(report)),
               KIMI_SM80_PREFILL_SHARD="guarded-rows" if shard else "off",
               KIMI_SM80_PREFILL_KEY_REUSE=str(int(shard if reuse is None else reuse)))
    dist = NS(all_gather_object=gather)
    modules = {
        "vllm.config": NS(CUDAGraphMode=NS(FULL_DECODE_ONLY="decode")),
        "torch": NS(Tensor=object, distributed=dist),
        "torch.distributed": dist,
        "vllm.distributed": NS(get_tp_group=lambda: NS(world_size=8, cpu_group=0)),
        "vllm.distributed.parallel_state": NS(
            get_world_group=lambda: NS(world_size=32, cpu_group=1),
            in_the_same_node_as=lambda *a, **kw: [True] * 8),
        "vllm.logger": NS(init_logger=Mock()),
        "vllm.platforms": NS(current_platform=NS(
            is_cuda=lambda: True, is_device_capability=lambda n: n == 80)),
    }
    with patch.dict(sys.modules, modules), patch.dict(os.environ, env, clear=True):
        from vllm.v1.attention.ops.sm80_tp_indexer import validate_startup
        validate_startup(cfg)


class Startup(unittest.TestCase):
    def test_supported(self):
        for model in ("kimi_k3", "kimi_k31"):
            check(model, report=True, eager=False, shard=True)
            for plan in ("off", "metadata", "metadata-store"):
                check(model, plan)
                check(model, plan, report=True)

    def test_integrated(self):
        args = dict(plan="metadata", integrated=True, eager=False, shard=True)
        check(**args)
        check(**(args | dict(plan="metadata-store")))
        for change in (dict(eager=True),dict(graph="full"),dict(shard=False),
                       dict(reuse=False),dict(layers=92),dict(seqs=2),
                       dict(model="other"),dict(plan="off")):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                check(**(args | change))

    def test_rejected(self):
        for flags in (dict(report=True), dict(plan="metadata")):
            for invalid in (dict(model="other"), dict(layers=92), dict(seqs=2)):
                with self.assertRaises(RuntimeError):
                    check(**flags, **invalid)
        for invalid in (dict(eager=False), dict(shard=True)):
            with self.assertRaises(RuntimeError):
                check(plan="metadata-store", **invalid)
