"""CPU contracts for C1 workspace and unchanged stock dense chunk geometry."""
import ast
import os
from pathlib import Path
import random
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from vllm.v1.worker import sm80_memory as memory

FLAG = "KIMI_SM80_C1_INDEXER_WORKSPACE"
MIB = 1024**2


def config(limit=1048576, factor=2, **parallel):
    pc = dict(tensor_parallel_size=8, pipeline_parallel_size=3,
              data_parallel_size=1, prefill_context_parallel_size=1,
              decode_context_parallel_size=1, enable_expert_parallel=False)
    pc.update(parallel)
    return NS(model_config=NS(max_model_len=limit),
              scheduler_config=NS(max_num_seqs=1), parallel_config=NS(**pc),
              attention_config=NS(sparse_mla_prefill_workspace_factor=factor))


def planner_functions():
    # Extract only pure functions, without importing the Triton runtime.
    path = Path(__file__).resolve().parents[1] / 'overlay/vllm/v1/attention/backends/mla/indexer.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    methods = {n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    nodes = [methods[n] for n in ('get_max_prefill_buffer_size','dense_logits_rows',
                                  '_split_indexer_prefill_chunks')]
    for n in nodes:
        n.decorator_list = []
    ns = dict(os=os,torch=torch,VllmConfig=NS)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns


class Memory(unittest.TestCase):
    def test_default_off_preserves_generic_capacity(self):
        with patch.dict(os.environ,{FLAG:'0'}):
            self.assertEqual(memory.gather_capacity(config(data_parallel_size=2),123),123)
            for length,factor in ((32768,5),(262144,5),(1048576,2)):
                self.assertEqual(planner_functions()['get_max_prefill_buffer_size'](config(length,factor)),8*factor*length)

    def test_c1_exact_max_length(self):
        with patch.dict(os.environ,{FLAG:'1'}):
            for length,factor in ((32768,5),(262144,5),(1048576,2)):
                self.assertEqual(planner_functions()['get_max_prefill_buffer_size'](config(length,factor)),length)
            self.assertEqual(16*1048576*132//MIB,2112)
            self.assertEqual(1048576*132//MIB,132)

    def test_unsupported_parallel_config_rejected(self):
        with patch.dict(os.environ,{FLAG:'1'}):
            for kw in (dict(tensor_parallel_size=16),dict(pipeline_parallel_size=2),
                       dict(data_parallel_size=2),dict(prefill_context_parallel_size=2),
                       dict(decode_context_parallel_size=2),dict(enable_expert_parallel=True)):
                with self.assertRaises(RuntimeError): memory.gather_capacity(config(**kw),2**28)
            c=config(); c.scheduler_config.max_num_seqs=2
            with self.assertRaises(RuntimeError): memory.gather_capacity(c,2**28)
            for limit,cap in ((0,100),(-1,100),(100,99)):
                with self.assertRaises(RuntimeError): memory.gather_capacity(config(limit),cap)

    def test_prefill_metadata_bound(self):
        for lengths in ([],[0],[1],[1048576]):
            memory.check_prefill_plan(torch.tensor(lengths,dtype=torch.int32),1048576)
        for lengths in ([-1],[1048577],[1,1]):
            with self.assertRaises(RuntimeError): memory.check_prefill_plan(lengths,1048576)
        for extent,reqs in ((-1,1),(1048577,1),(4,0),(4,2)):
            with self.assertRaises(RuntimeError): memory.check_chunk_extent(extent,1048576,reqs)

    def test_identical_actual_chunker_for_valid_c1(self):
        ns=planner_functions(); split=ns['_split_indexer_prefill_chunks']
        rng=random.Random(2027)
        for limit in (32768,262144,524288,1048576):
            for _ in range(150):
                length=rng.randint(1,limit)
                rows=rng.randint(1,min(4096,length))
                budget=rng.choice((16,64,128,512))*MIB
                seq=torch.tensor([length]); q=torch.tensor([rows])
                memory.check_prefill_plan(seq,limit)
                old=split(seq,q,40*limit,budget)
                new=split(seq,q,limit,budget)
                self.assertEqual(old,new)
                self.assertEqual(sum(t.stop-t.start for _,t in new),rows)
                self.assertTrue(all(r==slice(0,1) for r,_ in new))

    def test_long_context_window_edges(self):
        split=planner_functions()['_split_indexer_prefill_chunks']
        for length,expected in ((262144,512),(524288,256),(1048576,128)):
            for cap in (length,16*length):
                chunks=split(torch.tensor([length]),torch.tensor([4096]),cap,512*MIB)
                self.assertEqual(chunks[0][1],slice(0,expected))
                self.assertEqual(len(chunks),4096//expected)

    def test_graph_estimate_and_actual_charged_once(self):
        for estimate,actual in ((0,0),(100,80),(80,100),(100,0),(0,100)):
            x=memory.graph_accounting(1000,500,100,estimate,actual,margin=20)
            self.assertEqual(x['graph_charged_bytes'],max(estimate,actual))
            self.assertEqual(x['diagnostic_suggested_kv_bytes']-x['legacy_suggested_kv_bytes'],min(estimate,actual))
        self.assertEqual(memory.graph_accounting(10,9,9,9,9,margin=0)['diagnostic_suggested_kv_bytes'],0)
        with self.assertRaises(ValueError): memory.graph_accounting(100,50,-1,0,0)

    def test_disabled_report_never_reads_allocator(self):
        with patch.dict(os.environ,{'KIMI_SM80_MEMORY_REPORT':'0'}):
            memory.report_worker(None,'disabled')


if __name__=='__main__':
    unittest.main()
