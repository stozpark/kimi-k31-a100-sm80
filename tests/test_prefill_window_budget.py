from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from prefill_window_budget import windows, summarize, guarded_shape, local_pair_shape


class WindowBudget(unittest.TestCase):
    def test_exact_causal_coverage(self):
        rng=random.Random(20261212)
        for _ in range(100):
            n,b,m=rng.randint(1,1000),rng.randint(1,256),rng.randint(4,8192)
            got=list(windows(n,b,m))
            observed=[v for w in got for v in range(w["first_live"],w["last_live"]+1)]
            self.assertEqual(observed,list(range(1,n+1)))
            self.assertEqual(sum(w["live_pairs"] for w in got),n*(n+1)//2)
            self.assertTrue(all(w["allocated_pairs"]*4<=m or w["rows"]==1 for w in got))
            self.assertEqual(summarize(n,b,m)["windows"],len(got))

    def test_reported_length_cases(self):
        budget=512*1024**2
        for n,cap in ((75481,1778),(150953,889),(978841,137),(1048576,128)):
            s=summarize(n,4096,budget)
            self.assertEqual(s["final_full_window_rows"],cap)
            self.assertEqual(s["status"],"MODELED_NOT_MEASURED")
            self.assertGreaterEqual(s["local_pair_live_fraction"],s["guarded_live_fraction"])
            if n<262144:
                self.assertEqual(s["guarded_live_fraction"],0.)
                self.assertEqual(s["local_pair_live_fraction"],0.)
        s=summarize(978841,4096,budget)
        self.assertLess(s["guarded_live_fraction"],.1)
        self.assertGreater(s["local_pair_live_fraction"],.9)
        self.assertEqual(s["final_window_shapes"],{20:1,137:29})

    def test_policy_edges(self):
        for rows,width,g,l in ((1,262144,False,False),(2,262144,False,True),
                               (16,262143,False,False),(16,262144,True,True),
                               (128,1048576,True,True),(129,1048576,False,True),
                               (2048,1048576,False,False)):
            self.assertEqual((guarded_shape(rows,width),local_pair_shape(rows,width)),(g,l))
        for args in ((0,4096,512),(1,0,512),(1,4096,0),(1048577,4096,512)):
            with self.assertRaises(ValueError): list(windows(*args))


if __name__ == "__main__":
    unittest.main()
