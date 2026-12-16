"""CPU contracts, without CUDA or installed vLLM."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from scripts import launch, diagnose_sm80 as report
from vllm.v1.worker import sm80_diagnostics as diag
from vllm.v1.worker.sm80_pp_layer_profile import LayerProfiler, scheduled_shape


def shape():
    return NS(num_scheduled_tokens={"p":9},total_num_scheduled_tokens=9,
              scheduled_spec_decode_tokens={},scheduled_cached_reqs=None,
              scheduled_new_reqs=[NS(req_id="p",num_computed_tokens=0)])


class DiagnosticsTest(unittest.TestCase):
    def test_cli(self):
        base = ("--layout 4n-tp8-pp4 --rank 0 --head h --model m --text-only --seqs 1 "
                "--prefill-shard guarded-rows --prefill-key-reuse").split()
        def cmd(flags):
            return launch.command(launch.parser().parse_args(base+flags.split()))
        cmd("--diagnose-dir /tmp/run --diagnose-kernels --topk-probe /tmp/arms")
        flags = "--graph decode --kda-integrated --kda-prefill-plan metadata"
        cmd(flags)
        cmd(flags+"-store")
        for bad in ("--diagnose-kernels","--graph decode --diagnose-dir /tmp/t",
                    "--kda-prefill-plan metadata",flags+" --prefix",flags+" --prefill-shard off",
                    flags+" --prefill-score-block 8192",flags+" --graph eager"):
            with self.assertRaises(ValueError):
                cmd(bad)

    def test_capture_and_report(self):
        with tempfile.TemporaryDirectory() as root:
            d = diag.Diagnostics(root,0,0,False)
            with self.assertRaises(FileExistsError):
                diag.Diagnostics(root,0,0,False)
            c = dict(low=0,high=20,every=1,limit=1)
            s = shape()
            for i in (1,2):
                self.assertTrue(d.select(s,scheduled_shape(s),c))
                with patch("torch.cuda.synchronize"),d.capture({"phase":"prefill"}):
                    d.layer = 3
                    x = torch.tensor([[1,2] if i==1 else [2,1]],dtype=torch.int32)
                    diag.sample("prefill_raw",x,True)
                    x.zero_()
                    diag.sample("sparse_mla", torch.tensor([[i]],dtype=torch.bfloat16))
                    d.record = dict(phase="prefill",context_before=0,rows=9,spec_tokens=0,
                                    stage=0,tp_rank=0,pp=4,tp=8,complete=True,layers=[],
                                    stage_span_ms=3)
            rows = [json.loads(v) for v in d.path.read_text().splitlines()]
            a = report.compare(rows,1,2)["prefill"]
            self.assertEqual(a["first"]["any"]["reason"],"order_only")
            self.assertEqual(a["first"]["non_order"]["name"],"sparse_mla")
            self.assertEqual(report.summarize(rows)[0]["missing_ranks"],31)
            rows[1]["trace"][0]["multiset"]="other"
            self.assertEqual(report.compare(rows,1,2)["prefill"]["first"]["any"]["reason"],"multiset_changed")
            rows[1]["rows"]=10
            self.assertEqual(report.compare(rows,1,2)["prefill"]["matched_rank_steps"],0)

    def test_kernel(self):
        event = NS(device_type=torch.autograd.DeviceType.CUDA,name="k",
                   time_range=NS(elapsed_us=lambda:1500))
        self.assertEqual(diag.kernel_totals([event,event]),{"k":3.0})

    def test_layer_hooks(self):
        class Event:
            def elapsed_time(self,end): return 1.5
            def synchronize(self): pass
        with tempfile.TemporaryDirectory() as root:
            layer = torch.nn.Identity()
            layer.self_attn = torch.nn.Identity()
            layer.mlp = torch.nn.Identity()
            model = type("KimiLinearModel",(torch.nn.Module,),{})()
            model.start_layer,model.end_layer = 0,1
            model.layers = [layer]*93
            group = lambda: NS(rank_in_group=0,world_size=1)
            modules={"vllm.distributed":NS(get_pp_group=group,get_tp_group=group),
                     "vllm.logger":NS(init_logger=None)}
            with patch.dict(sys.modules,modules), patch.dict(os.environ, KIMI_SM80_DIAG_DIR=root,
                    KIMI_SM80_DIAG_KERNELS="0"), patch("torch.cuda.is_current_stream_capturing",return_value=False), \
                    patch("torch.cuda.current_stream",return_value=NS(cuda_stream=1)), \
                    patch("torch.cuda.synchronize"), patch.object(LayerProfiler,"_event",side_effect=Event):
                prof = LayerProfiler(model,dict(label="test",low=0,high=100,every=1,limit=1),"cpu")
                with prof.observe(shape()):
                    layer(torch.ones(12,2))
                prof.close()
                row = json.loads(prof.diag.path.read_text())
                self.assertTrue(row["complete"])
                self.assertEqual(row["trace"][0]["shape"],[2,2])
                self.assertEqual(row["layers"][0]["ms"],1.5)
