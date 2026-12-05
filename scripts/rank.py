#!/usr/bin/env python3
"""Rank only complete comparable C1 cells; not aggregate throughput."""
import argparse, json, math, pathlib, re, statistics

def rank(directory, ctx, output, repeats):
    groups={}
    for f in pathlib.Path(directory).glob('*.json'):
        m=re.fullmatch(r'(.+)-i(\d+)-c(\d+)-r(\d+)\.json',f.name)
        if not m or int(m[2])!=ctx or int(m[3])!=1: continue
        try:
            d=json.loads(f.read_text()); vals=[float(d['median_tpot_ms']),float(d['p95_tpot_ms']),float(d['median_ttft_ms'])]
            completed=int(d['completed']); failed=int(d.get('failed',0)); total=int(d['total_output'] if 'total_output' in d else d['total_output_tokens'])
            if completed!=8 or failed or total!=completed*output or not all(math.isfinite(x) and x>0 for x in vals): continue
            groups.setdefault(m[1],{})[int(m[4])]=vals
        except (ValueError,KeyError,TypeError,OverflowError): continue
    rows=[]
    for label, rs in groups.items():
        if not set(range(repeats)).issubset(rs): continue
        vv=[rs[i] for i in range(repeats)]
        rows.append({'label':label,'context':ctx,'repeats':repeats,'median_decode_tps':1000/statistics.median(v[0] for v in vv),'p95_tpot_ms':statistics.median(v[1] for v in vv),'median_ttft_ms':statistics.median(v[2] for v in vv)})
    return sorted(rows,key=lambda r:r['median_decode_tps'],reverse=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dir',default='reports'); p.add_argument('--context',type=int,required=True); p.add_argument('--output',type=int,default=512); p.add_argument('--repeats',type=int,default=3); a=p.parse_args()
    if min(a.context,a.output,a.repeats)<1: p.error('positive arguments required')
    print(json.dumps(rank(a.dir,a.context,a.output,a.repeats),indent=2))
if __name__=='__main__': main()
