#!/usr/bin/env python3
"""Repeatable vLLM benchmark runner. Separates C1 decode speed from aggregate throughput."""
import argparse, pathlib, shlex, subprocess, sys

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--label',required=True); p.add_argument('--out',default='reports'); p.add_argument('--contexts',type=int,nargs='+',default=[4096,32768]); p.add_argument('--concurrency',type=int,nargs='+',default=[1,4,8]); p.add_argument('--output',type=int,default=512); p.add_argument('--repeats',type=int,default=3); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    if not all(x>0 for x in a.contexts+a.concurrency+[a.output,a.repeats]): p.error('positive values required')
    if not a.label.replace('-','').replace('_','').isalnum(): p.error('invalid label')
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    failures=0
    for ctx in a.contexts:
        for c in a.concurrency:
            for i in range(a.repeats):
                n=max(8,4*c); name=f'{a.label}-i{ctx}-c{c}-r{i}.json'
                cmd=['vllm','bench','serve','--backend','vllm','--endpoint','/v1/completions','--base-url',a.url,'--model',a.model,'--served-model-name','kimi-k31','--trust-remote-code','--dataset-name','random','--random-input-len',str(ctx),'--random-output-len',str(a.output),'--random-range-ratio','0','--request-rate','inf','--max-concurrency',str(c),'--num-prompts',str(n),'--ignore-eos','--seed',str(100+i),'--save-result','--save-detailed','--result-dir',str(out),'--result-filename',name,'--metric-percentiles','50,95,99','--metadata',f'layout={a.label}',f'input_len={ctx}',f'concurrency={c}',f'output_len={a.output}',f'expected_requests={n}']
                print(shlex.join(cmd),flush=True)
                if a.dry_run: continue
                if (out/name).exists(): raise FileExistsError(out/name)
                with (out/(name+'.log')).open('w') as f:
                    r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                if r.returncode or not (out/name).is_file():
                    failures+=1
                    print(f'FAILED or MISSING: {name}',file=sys.stderr)
    if failures: raise SystemExit(f'{failures} benchmark trials failed')
if __name__=='__main__': main()
