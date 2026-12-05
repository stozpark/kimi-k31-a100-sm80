#!/usr/bin/env python3
"""Fail closed on wrong CUDA, GPU or missing checkpoint shards; no weight loading."""
import argparse, hashlib, json, pathlib, subprocess

def check_model(path):
    path=pathlib.Path(path)
    raw=(path/'config.json').read_bytes(); c=json.loads(raw); t=c['text_config']
    assert c['model_type']=='kimi_k31' and t['num_hidden_layers']==93
    assert t['num_attention_heads']==96 and t['num_experts']==896
    assert t['quantization_config']['format']=='mxfp4-pack-quantized'
    index=path/'model.safetensors.index.json'
    shards=sorted(set(json.loads(index.read_text())['weight_map'].values()))
    assert shards, 'empty weight map'
    sizes={f:(path/f).stat().st_size for f in shards}
    assert all(s>0 for s in sizes.values()), 'empty shard'
    return {'config_sha256':hashlib.sha256(raw).hexdigest(), 'index_sha256':hashlib.sha256(index.read_bytes()).hexdigest(), 'shards':len(shards), 'weight_bytes':sum(sizes.values()), 'heads':t['num_attention_heads'], 'expert_hidden':t.get('routed_expert_hidden_size')}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--nodes',type=int,choices=[3,4],required=True); p.add_argument('--out',required=True); a=p.parse_args()
    import torch, vllm
    assert (torch.version.cuda or '').startswith('13.'), f'CUDA 13 required, got {torch.version.cuda}'
    assert torch.cuda.device_count()==8, '8 visible GPUs per node required'
    gpus=[]
    for i in range(8):
        prop=torch.cuda.get_device_properties(i)
        assert (prop.major,prop.minor)==(8,0) and 'A100' in prop.name and prop.total_memory>75*2**30, prop
        with torch.cuda.device(i):
            x=torch.ones((32,32),device=f'cuda:{i}',dtype=torch.bfloat16)
            assert (x@x)[0,0].item()==32
        gpus.append({'name':prop.name,'bytes':prop.total_memory,'capability':[prop.major,prop.minor]})
    m=check_model(a.model)
    total=min(x['bytes'] for x in gpus)*8*a.nodes
    assert m['weight_bytes']<total, 'checkpoint bytes exceed physical HBM'
    reports={}
    for cmd in (['nvidia-smi','topo','-m'],['ibstat'],['ibdev2netdev'],['ip','-br','addr']):
        try:
            r=subprocess.run(cmd,text=True,capture_output=True,timeout=15); reports[' '.join(cmd)]={'rc':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
        except (OSError,subprocess.TimeoutExpired) as e: reports[' '.join(cmd)]={'error':str(e)}
    out={'torch':torch.__version__,'cuda':torch.version.cuda,'vllm':vllm.__version__,'arch_list':torch.cuda.get_arch_list(),'gpus':gpus,'checkpoint':m,'weight_only_fraction':m['weight_bytes']/total,'topology':reports,'warning':'Local checks only; not proof of Kimi kernel support or full-shard checksum.'}
    path=pathlib.Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
