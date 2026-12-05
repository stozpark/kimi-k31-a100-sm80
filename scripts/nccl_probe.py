#!/usr/bin/env python3
"""Measure actual small-message collective latency and large-message bandwidth."""
import argparse, json, os, pathlib, statistics

def main():
    import torch, torch.distributed as d
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--iters',type=int,default=100); a=p.parse_args()
    rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK']); world=int(os.environ['WORLD_SIZE'])
    assert world in (8,16,24,32) and a.iters>=10
    torch.cuda.set_device(local); d.init_process_group('nccl')
    try:
        records=[]
        for size in (14336,57344,114688,1048576,16777216,67108864):
            x=torch.zeros(size//2,device='cuda',dtype=torch.bfloat16)
            for _ in range(20): d.all_reduce(x)
            torch.cuda.synchronize(); d.barrier()
            samples=[]
            for _ in range(a.iters):
                start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
                start.record(); d.all_reduce(x); end.record(); end.synchronize()
                samples.append(start.elapsed_time(end)*1000)
            t=torch.tensor(samples,dtype=torch.float32,device='cuda'); d.all_reduce(t,op=d.ReduceOp.MAX)
            s=sorted(t.cpu().tolist()); med=statistics.median(s)
            records.append({'bytes':size,'p50_us':med,'p95_us':s[min(len(s)-1,int(.95*len(s)))], 'algorithmic_GBps':size/(med*1000)})
        if rank==0:
            out=pathlib.Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'world':world,'results':records},indent=2)); print(out)
    finally: d.destroy_process_group()
if __name__=='__main__': main()
