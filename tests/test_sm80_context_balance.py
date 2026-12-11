"""CPU tests of dynamic graph-safe indexer partitioning without vLLM."""
import importlib.util
import math
import pathlib
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'balance', ROOT / 'overlay/vllm/v1/attention/ops/sm80_context_balance.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Contract(unittest.TestCase):
    def test_cover_live_prefix_and_alignment(self):
        for page in (32, 64, 96, 192, 640):
            align = math.lcm(page, 64)
            cap, world = 1048576, 8
            width = math.ceil(cap / (world * align)) * align
            table = torch.arange(math.ceil(cap / page), dtype=torch.int32)[None, :]
            for n in (0, 1, 63, 2048, 32768, 262144, cap-3, cap):
                ends = torch.tensor([max(0, n-4), n], dtype=torch.int32)
                expected_span = math.ceil(n / (world*align)) * align
                lengths = []
                for rank in range(world):
                    start, local, local_table = m.balanced_partition(ends, table, width, page, rank, world)
                    self.assertEqual(int(start), rank * expected_span)
                    self.assertEqual(start.dtype, torch.int32)
                    self.assertEqual(local.dtype, torch.int32)
                    self.assertEqual(local_table.shape, (1, width//page))
                    self.assertEqual(int(start) % align, 0)
                    self.assertEqual(local.tolist(), [max(0,min(expected_span,e-int(start))) for e in ends.tolist()])
                    lengths.append(local)
                    live_pages = min(math.ceil(int(local.max())/page), table.shape[1]-int(start)//page)
                    live_pages = max(0, live_pages)
                    self.assertTrue(torch.equal(local_table[0,:live_pages], table[0,int(start)//page:int(start)//page+live_pages]))
                self.assertTrue(torch.equal(torch.stack(lengths).sum(0), ends.to(torch.int64)))

    def test_permuted_strided_table_and_invalid_pages(self):
        ends = torch.tensor([12345, 12348], dtype=torch.int32)
        table = torch.randperm(512, generator=torch.Generator().manual_seed(2027)).to(torch.int32).reshape(2,256)[:,::2]
        table[0, 51] = -1
        start, local, result = m.balanced_partition(ends, table, 8192, 64, 2, 8)
        page_start = int(start)//64
        for i in range(result.shape[1]):
            expected = table[:,page_start+i] if i < math.ceil(12348/(8*64)) and page_start+i < table.shape[1] else torch.full((2,),-1,dtype=torch.int32)
            self.assertTrue(torch.equal(result[:,i],expected))
        self.assertTrue(result.is_contiguous())

    def test_short_context_uses_all_ranks(self):
        ends = torch.tensor([32764,32768],dtype=torch.int32)
        table = torch.arange(16384,dtype=torch.int32)[None,:]
        parts = [m.balanced_partition(ends,table,131072,64,r,8)[1] for r in range(8)]
        self.assertEqual([int(p[-1]) for p in parts],[4096]*8)
        self.assertEqual([int(p[0]) for p in parts],[4096]*7+[4092])

    def test_empty_table_and_zero_length(self):
        ends = torch.zeros(2,dtype=torch.int32)
        for table in (torch.empty((1,0),dtype=torch.int32),torch.zeros((1,16),dtype=torch.int32)):
            start, local, pages = m.balanced_partition(ends,table,2048,64,7,8)
            self.assertEqual(int(start),0)
            self.assertFalse(bool(local.any()))
            self.assertTrue(bool((pages == -1).all()))

    def test_packet_score_bits_and_certificate_translation(self):
        start = torch.tensor(4096,dtype=torch.int32)
        packet = torch.tensor([[[1,0x3F800000],[-1,-8388608],[3,-2147483648]]],dtype=torch.int32)
        bits = packet[...,1].clone()
        m.globalize_packet(packet,start)
        self.assertEqual(packet[...,0].tolist(),[[4097,-1,4099]])
        self.assertTrue(torch.equal(packet[...,1],bits))
        ids = torch.tensor([[4097,-1,4099]],dtype=torch.int32)
        self.assertEqual(m.localize_selected(ids,start).tolist(),[[1,-4097,3]])
        counts = torch.arange(8,dtype=torch.int32)[None,:]
        before = counts.clone()
        m.restore_global_ends(counts,torch.tensor([10000],dtype=torch.int32))
        before[:,4] = 10000
        self.assertTrue(torch.equal(counts,before))

    def test_plan_recomputed_for_length_growth(self):
        ends = torch.tensor([32768],dtype=torch.int32)
        table = torch.arange(16384,dtype=torch.int32)[None,:]
        a = m.balanced_partition(ends,table,131072,64,7,8)
        ends.fill_(1048576)
        b = m.balanced_partition(ends,table,131072,64,7,8)
        self.assertEqual(a[2].shape,b[2].shape)
        self.assertEqual(int(a[0]),7*4096)
        self.assertEqual(int(b[0]),7*131072)
        self.assertEqual(int(a[1][0]),4096)
        self.assertEqual(int(b[1][0]),131072)


if __name__ == '__main__':
    unittest.main()
