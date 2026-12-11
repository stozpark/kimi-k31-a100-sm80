"""CPU tests of the actual PP layout and ring; CUDA/NCCL are mocked."""
import contextlib
import random
import sys
import types
import unittest
from unittest.mock import patch

import torch

from vllm.distributed.pp_transport.sm80_pp_layout import (
    Field, fields_of, packet_layout, pack_packet, unpack_packet,
)
from vllm.distributed.pp_transport.sm80_pp_overlap import (
    OverlapPP, SendRing, eligible_rows, wire_capacity,
)


class Stream:
    def __init__(self, sid, log):
        self.cuda_stream, self.log = sid, log

    def wait_event(self, event):
        self.log.append(("wait_event", self.cuda_stream, event.name))

    def wait_stream(self, stream):
        self.log.append(("wait_stream", self.cuda_stream, stream.cuda_stream))


class Event:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def record(self, stream):
        self.log.append(("record", self.name, stream.cuda_stream))


def scheduler(rows, *, scheduled=None, spec=None):
    return types.SimpleNamespace(total_num_scheduled_tokens=rows,
        num_scheduled_tokens={"r": rows} if scheduled is None else scheduled,
        scheduled_spec_decode_tokens={} if spec is None else spec)


class PPOverlap(unittest.TestCase):
    def ring(self):
        log = []
        main, side = Stream(1, log), Stream(2, log)
        ring = SendRing([torch.empty(128, dtype=torch.uint8) for _ in range(2)],
                        [Event(i, log) for i in range(2)])
        return ring, main, side, log

    def test_exact_capacity_across_residues(self):
        rng = random.Random(2027)
        for _ in range(60):
            tp = rng.choice((2, 4, 8, 16))
            limit = rng.randint(1, 400)
            fields = tuple(Field(str(i), rng.choice((torch.bfloat16, torch.float32,
                torch.int32, torch.int64)), (rng.randint(1, 39),)) for i in range(4))
            expected = max(packet_layout(fields, r, tp)[1] for r in range(1,limit+1))
            self.assertEqual(wire_capacity(fields,limit,tp),expected)

    def test_max_rows_may_be_smaller_packet(self):
        fields = (Field("odd",torch.float32,(33,)),)
        self.assertGreater(wire_capacity(fields,4096,8),packet_layout(fields,4096,8)[1])
        self.assertEqual(wire_capacity(fields,4096,8),packet_layout(fields,4095,8)[1])

    def test_dispatch(self):
        for r in (0,1,8,9,4095,4096,4097):
            self.assertEqual(eligible_rows(scheduler(r),4096),9<=r<=4096)
        self.assertFalse(eligible_rows(scheduler(16,scheduled={"a":8,"b":8}),4096))
        self.assertFalse(eligible_rows(scheduler(16,scheduled={"a":15}),4096))
        self.assertFalse(eligible_rows(scheduler(16,spec={"a":[1]}),4096))
        self.assertTrue(eligible_rows(scheduler(16,spec={"a":[]}),4096))

    def test_double_buffer_wait_only_on_reuse(self):
        ring,main,side,log = self.ring()
        for step in range(5):
            i,buf = ring.reserve(main)
            self.assertEqual(i,step%2)
            self.assertIs(buf,ring.packets[i])
            ring.commit(i,side)
        self.assertEqual(log,[('record',0,2),('record',1,2),
            ('wait_event',1,0),('record',0,2),('wait_event',1,1),
            ('record',1,2),('wait_event',1,0),('record',0,2)])

    def test_drain_transition(self):
        ring,main,side,log = self.ring()
        for _ in range(2):
            i,_ = ring.reserve(main); ring.commit(i,side)
        ring.drain(main)
        self.assertEqual(log[-2:],[('wait_event',1,0),('wait_event',1,1)])
        n=len(log)
        ring.drain(main)
        ring.reserve(main)
        self.assertEqual(len(log),n)

    def test_ring_invalid_state(self):
        ring,main,side,log = self.ring()
        with self.assertRaises(RuntimeError): ring.commit(0,side)
        i,_ = ring.reserve(main)
        with self.assertRaises(RuntimeError): ring.reserve(main)
        with self.assertRaises(RuntimeError): ring.commit(1,side)
        with self.assertRaises(RuntimeError): ring.drain(main)
        ring.commit(i,side)
        with self.assertRaises(RuntimeError): ring.reserve(Stream(9,log))

    def test_wire_reconstruction_bitwise(self):
        for rows in (9,16,31,32,65):
            tensors = {
                'hidden': torch.arange(rows*128,dtype=torch.int16).view(torch.bfloat16).reshape(rows,128),
                'aux': torch.arange(rows*33,dtype=torch.int32).view(torch.float32).reshape(rows,33),
                'pos': torch.arange(rows,dtype=torch.int64).reshape(rows,1),
            }
            # Include signed zero and a NaN payload in the actual wire bytes.
            tensors['hidden'].view(torch.int16)[0,:2] = torch.tensor([-32768,32705],dtype=torch.int16)
            slots,size = packet_layout(fields_of(tensors),rows,8)
            packets = []
            for rank in range(8):
                p=torch.empty(size,dtype=torch.uint8)
                pack_packet(tensors,p,slots,size,8,rank,False)
                packets.append(p)
                for j,s in enumerate(slots):
                    end = slots[j+1].offset if j+1<len(slots) else size
                    self.assertTrue(bool((p[s.offset+s.nbytes:end]==0).all()))
            for rank in range(8):
                out={k:torch.empty_like(t) for k,t in tensors.items()}
                unpack_packet(packets[rank],torch.cat(packets),out,slots,size,8,False)
                for k,t in tensors.items():
                    self.assertTrue(torch.equal(t.view(torch.uint8),out[k].view(torch.uint8)))

    def test_send_owns_snapshot_and_orders_event(self):
        ring,main,side,log = self.ring()
        t = torch.arange(9*4,dtype=torch.int32).reshape(9,4)
        fields = fields_of({'x':t})
        o=object.__new__(OverlapPP)
        o.device=torch.device('cpu'); o.ring=ring; o.send_stream=side
        o.transport=types.SimpleNamespace(tp=types.SimpleNamespace(world_size=2,rank_in_group=0),
                                          send_edge=types.SimpleNamespace(fields=fields))
        sent=[]
        def send(packet,dst,stream):
            log.append(('send',dst,stream.cuda_stream)); sent.append(packet)
        o.send_comm=types.SimpleNamespace(send=send)
        with patch.object(torch.cuda,'current_stream',return_value=main),patch.object(torch.cuda,'stream',side_effect=lambda _:contextlib.nullcontext()):
            o.send({'x':t},9)
            first=sent[0].clone(); t.fill_(999)
            o.send({'x':t},9)
            self.assertTrue(torch.equal(sent[0],first))
            self.assertFalse(torch.equal(sent[0],sent[1]))
        self.assertEqual(log,[('wait_stream',2,1),('send',1,2),('record',0,2),
                              ('wait_stream',2,1),('send',1,2),('record',1,2)])

    def test_recv_waits_before_reconstruct_and_blocks_reentry(self):
        log=[]; main=Stream(1,log); side=Stream(2,log)
        source={'x':torch.arange(9*4,dtype=torch.int32).reshape(9,4)}
        slots,size=packet_layout(fields_of(source),9,2)
        p=[torch.empty(size,dtype=torch.uint8) for _ in range(2)]
        for r in range(2): pack_packet(source,p[r],slots,size,2,r,False)
        o=object.__new__(OverlapPP); o.device=torch.device('cpu')
        o.recv_pending=False; o.recv_main=None; o.recv_stream=side
        o.recv_done=Event('recv',log); o.ring=None
        o.recv_packet=torch.empty(size,dtype=torch.uint8)
        o.gathered=torch.empty(2*size,dtype=torch.uint8)
        persistent={'x':torch.full_like(source['x'],-1)}
        o.transport=types.SimpleNamespace(tp=types.SimpleNamespace(world_size=2,device_group='tp'),
            recv_edge=types.SimpleNamespace(fields=fields_of(source)),persistent=persistent)
        def recv(packet,src,stream):
            log.append(('recv',src,stream.cuda_stream)); packet.copy_(p[0])
        def gather(out,packet,group):
            log.append(('gather',group)); out.copy_(torch.cat(p))
        o.recv_comm=types.SimpleNamespace(recv=recv)
        class Wrapper:
            def __init__(self,tensors,comm_postprocess):
                self.data=tensors; self.callbacks=comm_postprocess
        modules={'vllm.v1.worker.gpu_worker':types.SimpleNamespace(AsyncIntermediateTensors=Wrapper)}
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_stream',return_value=main),patch.object(torch.cuda,'stream',side_effect=lambda _:contextlib.nullcontext()),patch.object(torch.distributed,'all_gather_into_tensor',side_effect=gather):
            w=o.recv(9)
            self.assertTrue(bool((persistent['x']==-1).all()))
            with self.assertRaises(RuntimeError): o.recv(9)
            with self.assertRaises(RuntimeError): o.drain()
            w.callbacks[0]()
            self.assertTrue(torch.equal(persistent['x'],source['x']))
            self.assertFalse(o.recv_pending)
            o.drain()
        self.assertEqual(log,[('wait_stream',2,1),('recv',0,2),('record','recv',2),
                              ('wait_event',1,'recv'),('gather','tp')])


if __name__=='__main__':
    unittest.main()
