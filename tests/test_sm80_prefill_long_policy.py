"""Measured-shape policy and fail-closed short-window dispatch, CPU only."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

path = Path(__file__).resolve().parents[1] / "overlay/vllm/v1/attention/ops/sm80_prefill_shard.py"
spec = importlib.util.spec_from_file_location("prefill_policy", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class LongContextPolicy(unittest.TestCase):
    def test_reported_shapes(self):
        for rows in (16,24,32,128):
            for width in (32768,262144,1048576):
                self.assertEqual(m.long_context_shape(rows,width), width >= 262144)

    def test_conservative_boundaries(self):
        for rows,width,expected in (
            (15,262144,False),(16,262143,False),(16,262144,True),
            (128,1048576,True),(129,1048576,False),(32,1048577,False),
            (8,1048576,False),(32,524288,True),(64,500000,True),
        ):
            self.assertEqual(m.long_context_shape(rows,width),expected)

    def check_dispatch(self,mode,rows,width,*,reuse=True,direct=False,block=0,fused=False,error=False):
        # No actual scorer, selector, CUDA stream or collective may be touched.
        q=torch.empty((rows,32,128),dtype=torch.float8_e4m3fn)
        out=torch.full((rows,2048),-77,dtype=torch.int32)
        reports=[]
        def forbidden(*args,**kw):
            raise AssertionError("unexpected compute or collective")
        audit=types.SimpleNamespace(
            _emit=lambda tp,report:reports.append(report),
            _gather_objects=forbidden,replica_equal=forbidden,row_selection=forbidden,
            same_bits=forbidden,unique_sets_equal=forbidden)
        modules={
            "vllm.model_executor.layers.indexer_topk":types.SimpleNamespace(get_indexer_topk=forbidden),
            "vllm.v1.attention.ops.mqa_logits_triton":types.SimpleNamespace(fp8_mqa_logits_triton=forbidden),
            "vllm.v1.attention.ops.sm80_indexer_audit":audit,
        }
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,"is_current_stream_capturing",side_effect=forbidden):
            args=(mode,q,None,None,None,None,width,out,"auto",object())
            kwargs=dict(key_reuse=reuse,direct_bf16=direct,score_block=block,
                        fused_score=fused,long_context_only=True)
            if error:
                with self.assertRaisesRegex(ValueError,"long-context policy"):
                    m.run_window(*args,**kwargs)
            else:
                self.assertFalse(m.run_window(*args,**kwargs))
        self.assertTrue(bool((out==-77).all()))
        if not error and mode=="shadow-rows":
            self.assertEqual(len(reports),1)
            self.assertEqual(reports[0]["status"],"SKIP_SHAPE_POLICY")
        else:
            self.assertEqual(reports,[])

    def test_short_guarded_untouched(self):
        self.check_dispatch("guarded-rows",16,32768)

    def test_short_shadow_records_skip(self):
        self.check_dispatch("shadow-rows",128,32768)

    def test_unmeasured_rows_bypass(self):
        self.check_dispatch("guarded-rows",8,1048576)
        self.check_dispatch("guarded-rows",129,1048576)

    def test_other_optimizations_rejected(self):
        for kw in (dict(reuse=False),dict(direct=True),dict(block=8192),dict(fused=True)):
            self.check_dispatch("guarded-rows",16,32768,error=True,**kw)
        self.check_dispatch("guarded",16,32768,error=True)


if __name__=="__main__":
    unittest.main()
