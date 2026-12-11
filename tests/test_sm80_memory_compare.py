"""Synthetic complete and incomplete per-rank memory report fixtures."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('compare',Path(__file__).resolve().parents[1]/'scripts/sm80_memory_compare.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def reports(tight, capture=True):
    out=[]
    for s in range(3):
        for t in range(8):
            common=dict(schema=1,tp=8,pp=3,max_num_seqs=1,c1_indexer_workspace=tight,
                        stage=s,tp_rank=t,rank=s*8+t,total_bytes=80000,max_model_len=1048576,
                        batch_tokens=4096,spec_tokens=4,enforce_eager=False,free_bytes=10000)
            out.append(dict(**common,phase='before_profile',requested_bytes=9000))
            out.append(dict(**common,phase='after_profile',requested_bytes=9000,
                            scratch_lane_bytes=[1000 if tight else 2000,500],
                            available_kv_bytes=(2000 if tight else 1000)+s*100,
                            graph_estimate_bytes=400))
            if capture:
                out.append(dict(**common,phase='before_capture'))
                out.append(dict(**common,phase='after_capture',graph_actual_bytes=350))
                out.append(dict(**common,phase='graph_accounting'))
    return out


class Compare(unittest.TestCase):
    def test_all_ranks_and_dedup(self):
        a,b=reports(False),reports(True)
        result=m.compare(a+a,b+b,3)
        self.assertEqual(result['workers'],24)
        self.assertEqual(result['min_rank_gain_bytes'],1000)
        self.assertEqual(result['candidate_min_rank_kv_budget_bytes'],2000)
        self.assertTrue(result['complete_capture_logs'])
        self.assertTrue(all(x['scratch_saved_bytes']==1000 for x in result['ranks']))

    def test_partial_capture_not_qualification(self):
        result=m.compare(reports(False,False),reports(True),3)
        self.assertFalse(result['complete_capture_logs'])
        self.assertTrue(all(x['baseline_graph_actual_bytes'] is None for x in result['ranks']))

    def test_missing_rank_or_mixed_run(self):
        a,b=reports(False),reports(True)
        with self.assertRaises(ValueError): m.compare(a[5:],b,3)
        bad=copy.deepcopy(b[0]); bad['free_bytes']+=1
        with self.assertRaises(ValueError): m.compare(a,b+[bad],3)

    def test_changed_configuration_rejected(self):
        a,b=reports(False),reports(True)
        for field,value in (('batch_tokens',8192),('spec_tokens',0),('requested_bytes',8500)):
            bb=copy.deepcopy(b)
            for x in bb:
                if field in x: x[field]=value
            with self.assertRaises(ValueError): m.compare(a,bb,3)


if __name__=='__main__':
    unittest.main()
