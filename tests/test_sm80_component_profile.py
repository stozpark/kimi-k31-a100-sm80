"""CPU test of component hooks and nested/non-additive profile aggregation."""
import copy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from test_sm80_profile_plan import plan, profiler, profiles, scheduler, config


def component_profiles():
    records=profiles()
    for r in records:
        r['component_profile']=True
        for v in r['layers']:
            dsa=v['kind']=='DSA'
            v['kind']='KimiK3DSAAttention' if dsa else 'KimiK3DeltaAttention'
            ms=v['ms']
            v['components']=dict(attention_ms=.3*ms,mlp_ms=.6*ms,mlp_kind='KimiMoE',
                                 indexer_expected=dsa,indexer_ms=.1*ms if dsa and v['layer']%8==3 else None)
    return records


class Components(unittest.TestCase):
    def test_non_additive_indexer(self):
        a=plan.component_summary(component_profiles(),'test')
        self.assertAlmostEqual(sum(a['fractions'].values()),1.)
        self.assertAlmostEqual(a['fractions']['moe'],.6)
        self.assertAlmostEqual(a['fractions']['kda_attention']+a['fractions']['dsa_attention'],.3)
        self.assertAlmostEqual(a['fractions']['layer_remainder'],.1)
        self.assertAlmostEqual(a['nested_indexer']['fraction_of_observed_parent'],1/3)
        self.assertLess(a['nested_indexer']['observed_fraction'],1.)
        self.assertAlmostEqual(sum(a['components_ms'].values()),a['mean_layer_sum_ms'])

    def test_reject_incomplete_all_lanes(self):
        base=component_profiles()
        for key,value in (('attention_ms',None),('mlp_ms',1e9),('indexer_ms',1.0)):
            x=copy.deepcopy(base); x[0]['layers'][0]['components'][key]=value
            with self.assertRaises(ValueError): plan.component_summary(x,'test')
        with self.assertRaises(ValueError): plan.component_summary(base[:-1],'test')

    def test_real_hooks_with_mock_events_and_missing_nested_indexer(self):
        class KimiK3DSAAttention(torch.nn.Module):
            def __init__(self,call):
                super().__init__(); self.dsa_indexer=torch.nn.Identity(); self.call=call
            def forward(self,x): return self.dsa_indexer(x) if self.call else x
        class KimiMoE(torch.nn.Identity): pass
        class Layer(torch.nn.Module):
            def __init__(self,call):
                super().__init__(); self.self_attn=KimiK3DSAAttention(call); self.mlp=KimiMoE()
            def forward(self,x): return self.mlp(self.self_attn(x))+1
        class KimiLinearModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.start_layer=30; self.end_layer=32
                self.layers=torch.nn.ModuleList([Layer(i==30) for i in range(93)])
            def forward(self,x):
                for i in range(30,32): x=self.layers[i](x)
                return x
        tick=[]; logs=[]
        class Event:
            def __init__(self,enable_timing): pass
            def record(self,stream): self.t=len(tick); tick.append(self.t)
            def synchronize(self): pass
            def elapsed_time(self,other): return float(other.t-self.t)
        modules={'vllm.distributed':NS(get_pp_group=lambda:NS(rank_in_group=1,world_size=3),
                                     get_tp_group=lambda:NS(rank_in_group=0,world_size=8)),
                 'vllm.logger':NS(init_logger=lambda _:None)}
        m=KimiLinearModel()
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_stream',return_value=NS(cuda_stream=1)),patch.object(torch.cuda,'Event',Event),patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            p=profiler.LayerProfiler(m,config(components=True),'cpu',emit=logs.append)
            with p.observe(scheduler()): self.assertEqual(m(torch.tensor(0)).item(),2)
            self.assertTrue(logs[0]['component_profile'])
            a,b=[v['components'] for v in logs[0]['layers']]
            self.assertGreater(a['attention_ms'],a['indexer_ms'])
            self.assertTrue(b['indexer_expected'])
            self.assertIsNone(b['indexer_ms'])
            self.assertEqual(a['mlp_kind'],'KimiMoE')
            p.close()
            self.assertFalse(m.layers[30].self_attn._forward_hooks)
            self.assertFalse(m.layers[30].mlp._forward_hooks)


if __name__=='__main__': unittest.main()
