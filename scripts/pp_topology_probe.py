#!/usr/bin/env python3
"""Isolated TP8 local collectives and adjacent-node PP ping-pong (no model)."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
from statistics import median
import time

from pp_transport_evidence import topology_groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pp',type=int,choices=(3,4),required=True)
    p.add_argument('--sizes',type=int,nargs='+',default=[14336,57344,114688,1048576])
    p.add_argument('--iters',type=int,default=100)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if (min(a.iters,a.repeats)<1 or len(set(a.sizes))!=len(a.sizes)
            or any(n<2 or n%2 or n>64*1024**2 for n in a.sizes)):
        p.error('distinct positive even sizes <=64 MiB and positive iterations required')
    import torch
    import torch.distributed as dist
    rank,local,world,local_world=(int(os.environ[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
    nodes,edges=topology_groups(a.pp)
    if world!=8*a.pp or local_world!=8 or rank%8!=local:
        raise RuntimeError('require contiguous eight-rank nodes')
    torch.cuda.set_device(local)
    device=torch.device('cuda',local)
    if torch.cuda.get_device_capability(device)!=(8,0):
        raise RuntimeError('SM80 required')
    timeout=timedelta(minutes=5)
    dist.init_process_group('nccl',timeout=timeout)
    try:
        cpu=dist.new_group(backend='gloo',timeout=timeout)
        hosts=[None]*world
        dist.all_gather_object(hosts,(socket.gethostname(),local),group=cpu)
        if any([hosts[r][1] for r in node]!=list(range(8)) or len({hosts[r][0] for r in node})!=1 for node in nodes) or len({hosts[n[0]][0] for n in nodes})!=a.pp:
            raise RuntimeError('rank/host topology mismatch')
        # All ranks create the same groups in the same order, including nonmembers.
        tp_group=None
        pp_groups={}
        for n,node in enumerate(nodes):
            group=dist.new_group(list(node),backend='nccl',timeout=timeout)
            if rank in node: tp_group=group
        for edge,pairs in enumerate(edges):
            for lane,pair in enumerate(pairs):
                group=dist.new_group(list(pair),backend='nccl',timeout=timeout)
                if rank in pair: pp_groups[edge]=(pair,group)

        def verify(ok):
            flags=[None]*world
            dist.all_gather_object(flags,bool(ok),group=cpu)
            if not all(flags): raise RuntimeError('collective payload parity failed')

        def measure(fn,active,expected):
            if active:
                for _ in range(10): fn()
            torch.cuda.synchronize(device)
            samples=[]
            for _ in range(a.repeats):
                dist.barrier(group=cpu)
                t0=time.perf_counter()
                if active:
                    for _ in range(a.iters): fn()
                    torch.cuda.synchronize(device)
                local_us=(time.perf_counter()-t0)*1e6/a.iters if active else None
                all_us=[None]*world
                dist.all_gather_object(all_us,local_us,group=cpu)
                if {i for i,v in enumerate(all_us) if v is not None}!=set(expected):
                    raise RuntimeError('missing rank timing')
                samples.append(all_us)
            return samples

        results=[]
        for size in a.sizes:
            # A rank-local full BF16 buffer for AR; zeros avoid overflow in repeats.
            x=torch.full((size//2,),local+1,dtype=torch.bfloat16,device=device)
            dist.all_reduce(x,group=tp_group)
            verify((x==36).all().item())
            x.zero_()
            samples=measure(lambda:dist.all_reduce(x,group=tp_group),True,range(world))
            results.append(dict(op='tp_allreduce',bytes_full_per_rank=size,rank_samples_us=samples,
                node_median_max_rank_us=[median(max(s[r] for r in n) for s in samples) for n in nodes]))
            del x
            shard=torch.full((size,),local,dtype=torch.uint8,device=device)
            gathered=torch.empty(8*size,dtype=torch.uint8,device=device)
            def gather(): dist.all_gather_into_tensor(gathered,shard,group=tp_group)
            gather()
            verify(all((part==i).all().item() for i,part in enumerate(gathered.view(8,size))))
            samples=measure(gather,True,range(world))
            results.append(dict(op='tp_allgather',bytes_shard_per_rank=size,bytes_output_per_rank=8*size,rank_samples_us=samples,
                node_median_max_rank_us=[median(max(s[r] for r in n) for s in samples) for n in nodes]))
            del shard,gathered
            # Eight concurrent lane pairs per adjacent-node edge, then next edge.
            for edge,pairs in enumerate(edges):
                active=edge in pp_groups
                if active:
                    (src,dst),group=pp_groups[edge]
                    tx=torch.full((size,),local+1,dtype=torch.uint8,device=device)
                    rx=torch.empty_like(tx)
                    def pingpong():
                        if rank==src:
                            dist.send(tx,dst=dst,group=group)
                            dist.recv(rx,src=dst,group=group)
                        else:
                            dist.recv(rx,src=src,group=group)
                            dist.send(rx,dst=src,group=group)
                    pingpong()
                    ok=(rx==local+1).all().item()
                else:
                    pingpong=None
                    ok=True
                verify(ok)
                samples=measure(pingpong,active,[r for pair in pairs for r in pair])
                senders=[src for src,dst in pairs]
                results.append(dict(op='pp_adjacent_pingpong',edge=edge,bytes_per_lane_per_direction=size,
                    rank_samples_us=samples,median_max_sender_roundtrip_us=median(max(s[r] for r in senders) for s in samples)))
                if active: del tx,rx
        if rank==0:
            result=dict(status='RAW_SERIAL_TOPOLOGY_PROBE_ONLY',tp=8,pp=a.pp,hosts=hosts,
                iters=a.iters,repeats=a.repeats,results=results,
                warning='Wall time per operation averaged within a repeat; not p95, wire-only latency, graph timing or model critical path. P2P is eight concurrent round trips on one edge; do not halve RTT or sum edge times to infer TPOT. TP sizes and P2P sizes have different payload meanings.')
            a.out.parent.mkdir(parents=True,exist_ok=True)
            with a.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
            print(a.out,flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__': main()
