#!/usr/bin/env python3
"""Inventory exact installed model/kernel dispatch points and record source hashes."""
import argparse, hashlib, importlib.util, json, pathlib, re
PAT=re.compile(r'(?i)\b(?:SM80|ampere|marlin|mxfp4|dspark|sparse_mla|indexer|supports_pp|pipeline_parallel|compute_capability|cuda_graph|cudagraph)\b|kimi_k3|is_device_capability')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',help='vllm package root'); p.add_argument('--out',required=True); a=p.parse_args()
    root=pathlib.Path(a.root) if a.root else pathlib.Path(importlib.util.find_spec('vllm').origin).parent
    if not root.is_dir(): p.error('source root missing')
    results=[]
    for f in sorted(root.rglob('*.py')):
        rel=str(f.relative_to(root)); low=rel.lower()
        if not any(s in low for s in ('kimi','dspark','marlin','sparse_mla','indexer','specialized_decode/ampere','mxfp4')): continue
        b=f.read_bytes(); lines=b.decode('utf-8',errors='replace').splitlines()
        hits=[{'line':i,'text':s.strip()} for i,s in enumerate(lines,1) if PAT.search(s)]
        if hits: results.append({'path':rel,'sha256':hashlib.sha256(b).hexdigest(),'hits':hits})
    out=pathlib.Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'files':results,'warning':'Inventory only; no patches or compatibility claims.'},indent=2)); print(f'{len(results)} files -> {out}')
    if not results: raise SystemExit('No relevant sources found')
if __name__=='__main__': main()
