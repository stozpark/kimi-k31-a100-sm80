"""CPU execution of diagnostic helpers and exact PP planner; CUDA is mocked."""
import copy
import importlib.util
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from vllm.v1.attention.ops import sm80_prefill_telemetry as telemetry
from vllm.v1.worker import sm80_pp_layer_profile as profiler

spec = importlib.util.spec_from_file_location(
    'plan', Path(__file__).resolve().parents[1] / 'scripts/sm80_pp_plan.py')
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


def scheduler(rows=16,before=100,output=0,spec=0,new=False):
    return NS(num_scheduled_tokens={'r':rows},total_num_scheduled_tokens=rows,
              scheduled_spec_decode_tokens={'r':[0]*spec},
              scheduled_new_reqs=[NS(req_id='r',num_computed_tokens=before)] if new else [],
              scheduled_cached_reqs=NS(req_ids=[] if new else ['r'],
                  num_computed_tokens=[] if new else [before],
                  num_output_tokens=[] if new else [output]))


def config(**kw):
    return dict(label='test',phase='prefill',every=1,limit=3,low=0,high=1048576,**kw) if not kw else {
        **config(),**kw}


def profiles():
    result=[]
    for step in (1,2,3):
        for stage,(lo,hi) in enumerate(((0,31),(31,62),(62,93))):
            for rank in range(8):
                result.append(dict(schema=1,label='test',step=step,stage=stage,pp=3,tp_rank=rank,tp=8,
                    start_layer=lo,end_layer=hi,complete=True,phase='prefill',rows=16,
                    context_before=1000*step,context_after=1000*step+16,spec_tokens=0,
                    stage_span_ms=100+rank,
                    layers=[dict(layer=i,kind='DSA' if i%4==3 else 'KDA',ms=i+rank+step+1.)
                            for i in range(lo,hi)]))
    return result


class Diagnostics(unittest.TestCase):
    def test_scope(self):
        self.assertIsNone(telemetry.parse_scope('off'))
        self.assertEqual(telemetry.parse_scope('4:262144:1048576'),(4,262144,1048576))
        for x in ('0:1:2','1:5:4','1:0:3','x','1:2:3:4'):
            with self.assertRaises(ValueError): telemetry.parse_scope(x)

    def test_budget_per_layer(self):
        c={}
        d=lambda l,w: telemetry.audit_decision(c,l,16,w,2,100,200)
        self.assertEqual(d('a',99),(False,0,'width'))
        self.assertEqual(d('a',100),(True,0,'sample'))
        self.assertEqual(d('a',200),(True,1,'sample'))
        self.assertEqual(d('a',101),(False,2,'budget'))
        self.assertEqual(d('b',100),(True,0,'sample'))

    def test_shadow_consensus(self):
        key='vllm.v1.attention.ops.sm80_indexer_audit'
        with patch.object(telemetry,'_audit_counts',{}):
            with patch.dict(sys.modules,{key:NS(_gather_objects=lambda d,tp:[d]*8)}):
                self.assertEqual(telemetry.select_shadow(None,'a',16,100,1,100,200),(True,'sample'))
                self.assertEqual(telemetry.select_shadow(None,'a',16,100,1,100,200),(False,'budget'))
            with patch.dict(sys.modules,{key:NS(_gather_objects=lambda d,tp:[d,None])}):
                with self.assertRaisesRegex(RuntimeError,'mismatch'): telemetry.select_shadow(None,'a',16,100,1,100,200)

    def test_histogram_snapshot_dedup(self):
        logs=[]
        s=telemetry.WindowStats(0,0,'live',emit=logs.append,every=2,run='a')
        s.add('l0',16,100,'stock','shape_policy',live=1000)
        s.add('l0',16,200,'shadow','audited',live=3000,rejected=1,recomputed=1)
        s.add('l0',32,100,'guarded','accepted',live=2000)
        s.flush(); s.flush()
        self.assertEqual(len(logs),2)
        result=plan.summarize_windows([logs[1],logs[0],logs[1]],3)
        self.assertEqual(result['windows'],3)
        self.assertEqual(result['missing_stage_logs'],[1,2])
        self.assertAlmostEqual(result['candidate_window_fraction'],2/3)
        self.assertAlmostEqual(result['candidate_live_pair_fraction'],5/6)
        self.assertEqual(result['by_route']['shadow:audited']['rejected_rows'],1)
        self.assertEqual(result['allocated_pairs'],8000)
        with self.assertRaises(ValueError): s.add('l0',16,100,'stock','bad',live=1601)

    def test_shape_stats_never_claim_live_pairs(self):
        logs=[]; s=telemetry.WindowStats(1,8,'shape',emit=logs.append,run='b')
        s.add('l1',128,1048576,'stock','mode_off'); s.flush()
        self.assertIsNone(plan.summarize_windows(logs)['live_pairs'])
        self.assertEqual(plan.summarize_windows(logs)['candidate_window_fraction'],0)
        conflict=copy.deepcopy(logs[0]); conflict['run']='restart'
        with self.assertRaises(ValueError): plan.summarize_windows([logs[0],conflict])

    def test_scheduler_shape(self):
        self.assertEqual(profiler.scheduled_shape(scheduler(new=True))['phase'],'prefill')
        self.assertEqual(profiler.scheduled_shape(scheduler())['context_after'],116)
        self.assertEqual(profiler.scheduled_shape(scheduler(output=3,spec=4))['phase'],'decode')
        self.assertIsNone(profiler.scheduled_shape(scheduler(new=True,spec=1)))
        x=scheduler(); x.num_scheduled_tokens['other']=1
        self.assertIsNone(profiler.scheduled_shape(x))

    def test_profile_configuration(self):
        self.assertIsNone(profiler.parse_config('off'))
        self.assertEqual(profiler.parse_config(json.dumps(config())),config())
        for kw in (dict(limit=0),dict(every=0),dict(low=200,high=100),dict(label=''),dict(phase='bad')):
            with self.assertRaises(ValueError): profiler.parse_config(json.dumps(config(**kw)))

    def test_actual_hook_dispatch_with_mock_events(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.self_attn=torch.nn.Identity()
            def forward(self,x): return x+1
        class KimiLinearModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.start_layer=30; self.end_layer=33
                self.layers=torch.nn.ModuleList([Layer() for _ in range(93)])
            def forward(self,x):
                for i in range(30,33): x=self.layers[i](x)
                return x
        tick=[]; sync=[]; logs=[]
        class Event:
            def __init__(self,enable_timing): self.t=None
            def record(self,stream): self.t=len(tick); tick.append(self.t)
            def synchronize(self): sync.append(self.t)
            def elapsed_time(self,other): return float(other.t-self.t)
        modules={'vllm.distributed':NS(get_pp_group=lambda:NS(rank_in_group=1,world_size=3),
                                     get_tp_group=lambda:NS(rank_in_group=0,world_size=8)),
                 'vllm.logger':NS(init_logger=lambda _:None)}
        m=KimiLinearModel()
        with patch.dict(sys.modules,modules),patch.object(torch.cuda,'current_stream',return_value=NS(cuda_stream=1)),patch.object(torch.cuda,'Event',Event),patch.object(torch.cuda,'is_current_stream_capturing',return_value=False):
            p=profiler.LayerProfiler(m,config(every=2,limit=2),'cpu',emit=logs.append)
            for _ in range(5):
                with p.observe(scheduler()): self.assertEqual(m(torch.tensor(0)).item(),3)
            self.assertEqual([x['step'] for x in logs],[1,3])
            self.assertEqual(len(sync),2)
            self.assertTrue(all(x['complete'] for x in logs))
            self.assertEqual([x['layer'] for x in logs[0]['layers']],[30,31,32])
            p.close(); self.assertFalse(m.layers[30]._forward_hooks)


class Planner(unittest.TestCase):
    def test_aggregate_complete_all_ranks(self):
        a=plan.aggregate_layer_profiles(profiles(),'test')
        self.assertEqual(a['samples'],3)
        self.assertEqual(a['baseline'],[31,31,31])
        self.assertEqual(a['layer_ms'],[i+10. for i in range(93)])
        self.assertEqual(a['stage_span_ms'],[107,107,107])

    def test_reject_incomplete_or_conflicting(self):
        base=profiles()
        with self.assertRaises(ValueError): plan.aggregate_layer_profiles(base[:-1],'test')
        for field,value in (('complete',False),('context_after',9999),('end_layer',30)):
            x=copy.deepcopy(base); x[0][field]=value
            with self.assertRaises(ValueError): plan.aggregate_layer_profiles(x,'test')
        x=copy.deepcopy(base[0]); x['stage_span_ms']=999
        with self.assertRaises(ValueError): plan.aggregate_layer_profiles(base+[x],'test')

    def test_exact_minimax_vs_exhaustive(self):
        rng=random.Random(2027)
        for _ in range(60):
            n=rng.randint(6,11); p=rng.choice((3,4))
            sc=[dict(label=str(s),weight=rng.choice((.5,1.,2.)),
                     layer_ms=[rng.randint(1,20) for _ in range(n)]) for s in range(2)]
            blocked={rng.randrange(1,n)}
            mem=dict(layer_bytes=[rng.randrange(1,8) for _ in range(n)],
                     stage_fixed_bytes=[rng.randrange(3) for _ in range(p)],
                     stage_budget_bytes=[rng.randrange(8,27) for _ in range(p)])
            valid=[]
            for cuts in itertools.combinations(range(1,n),p-1):
                if blocked.intersection(cuts): continue
                bounds=(0,)+cuts+(n,)
                ranges=list(zip(bounds,bounds[1:]))
                if any(sum(mem['layer_bytes'][i:j])+mem['stage_fixed_bytes'][k]>mem['stage_budget_bytes'][k] for k,(i,j) in enumerate(ranges)): continue
                valid.append(max(s['weight']*p*sum(s['layer_ms'][i:j])/sum(s['layer_ms']) for s in sc for i,j in ranges))
            if not valid:
                with self.assertRaises(ValueError): plan.optimize(sc,p,forbidden=blocked,memory=mem)
            else:
                a=plan.optimize(sc,p,forbidden=blocked,memory=mem)
                self.assertAlmostEqual(a['objective'],min(valid),places=12)
                self.assertTrue(a['candidate']['constraints_fit'])

    def test_full_93_layer_pp3_pp4(self):
        s=plan.aggregate_layer_profiles(profiles(),'test'); s['weight']=1.
        for p,base in ((3,[31,31,31]),(4,[24,23,23,23])):
            a=plan.optimize([s],p,baseline=base)
            self.assertEqual(sum(a['candidate']['parts']),93)
            self.assertLessEqual(a['objective'],a['baseline']['objective'])
            self.assertFalse(a['memory_constraints_supplied'])

    def test_log_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'worker.log'
            x=profiles()[0]
            p.write_text('prefix '+plan.MARKER+json.dumps(x)+'\n',encoding='utf-8')
            self.assertEqual(list(plan.records([p],plan.MARKER)),[x])
            p.write_text(plan.MARKER+'{truncated\n',encoding='utf-8')
            with self.assertRaises(ValueError): list(plan.records([p],plan.MARKER))


if __name__=='__main__':
    unittest.main()
