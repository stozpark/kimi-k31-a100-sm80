"""CPU reference contracts only; these tests do not execute CUDA or the engine."""
from collections import Counter
from fractions import Fraction as F
import importlib.util
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

P = Path(__file__).resolve().parents[1] / 'overlay/vllm/v1/core/sched/sm80_history_prefix.py'
spec = importlib.util.spec_from_file_location('history_prefix', P)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class Tests(unittest.TestCase):
    def test_censoring_and_invalid_observations(self):
        p = policy.PrefixPolicy([20,21,23,24])
        self.assertTrue(p.observe(4,2))
        self.assertTrue(p.observe(1,1))
        self.assertTrue(p.observe(4,0))
        self.assertEqual(p.trials,[3,1,1,0])
        self.assertEqual(p.success,[2,1,0,0])
        for bad in [(0,0),(5,0),(2,3),(2,-1)]:
            self.assertFalse(p.observe(*bad))
        self.assertEqual(p.observations,3)

    def test_width_probe_and_cost_validation(self):
        p=policy.PrefixPolicy([20,30,40,50])
        for _ in range(12): p.observe(4,0)
        self.assertEqual([p.choose(4) for _ in range(8)],[1]*7+[4])
        self.assertEqual(p.choose(1),1)
        for bad in ('20,21','20,19,22,23','20,nan,22,23','20,0,22,23'):
            with self.assertRaises(ValueError): policy.parse_costs(bad,4)
        self.assertEqual(policy.parse_costs('20,21,22,23',4),(20.,21.,22.,23.))

    def test_never_trim_inflight_or_structured(self):
        base=dict(is_prefill_chunk=False,use_structured_output=False,has_encoder_inputs=False,
                  num_output_placeholders=0,num_output_placeholder_steps=0,
                  num_computed_tokens=9,num_tokens=10,spec_token_ids=[-1]*4)
        self.assertTrue(policy.eligible(SimpleNamespace(**base)))
        for key,val in [('is_prefill_chunk',True),('use_structured_output',True),
                        ('has_encoder_inputs',True),('num_output_placeholders',1),
                        ('num_output_placeholder_steps',1),('num_computed_tokens',8),
                        ('spec_token_ids',[])]:
            self.assertFalse(policy.eligible(SimpleNamespace(**(base|{key:val}))))

    def test_pair_completion_reference(self):
        # Model arbitrary arrival order of *final* split-K tile writers.
        # Exactly one finisher per (route block, paired output tile), no spin.
        rng=random.Random(2027)
        for blocks in (1,2,16,128):
            for half_tiles in (1,2,4,8):
                n=half_tiles*2*64
                work=[(b,t) for b in range(blocks) for t in range(2*half_tiles)]
                rng.shuffle(work)
                counts=Counter(); finish=Counter()
                for b,t in work:
                    key=b*(n//32)+t%half_tiles
                    old=counts[key]; counts[key]+=1
                    if old==1: finish[key]+=1
                self.assertEqual(len(counts),blocks*half_tiles)
                self.assertTrue(all(x==2 for x in counts.values()))
                self.assertEqual(finish,Counter({k:1 for k in counts}))

    def test_standard_rejection_marginal(self):
        # Exact rational identity per position; verifies the mathematical
        # argument, not the vLLM rejection kernel or adaptive integration.
        p=(F(1,7),F(2,7),F(4,7)); q=(F(1,2),F(1,4),F(1,4))
        accepted=tuple(min(a,b) for a,b in zip(p,q))
        reject=1-sum(accepted)
        residual=tuple(max(a-b,0) for a,b in zip(p,q))
        self.assertEqual(sum(residual),reject)
        marginal=tuple(a+reject*r/reject for a,r in zip(accepted,residual))
        self.assertEqual(marginal,p)


if __name__=='__main__': unittest.main()
