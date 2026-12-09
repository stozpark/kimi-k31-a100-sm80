"""CPU checks of grouped-route/split-K indexing contracts and tuning gate.

These are algorithmic reference tests, not execution of Triton kernels.
"""
import itertools
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from select_mma import select


class Tests(unittest.TestCase):
    def test_route_groups(self):
        rng=random.Random(2718)
        for m,r in itertools.product(range(1,9),range(1,33)):
            for ids in ([0]*(m*r),[-1]*(m*r),
                        [rng.randrange(-1,9) for _ in range(m*r)]):
                got={}
                if m==1:
                    for anchor,e in enumerate(ids):
                        if e>=0:
                            got[anchor]=(e,[anchor])
                else:
                    for anchor,e in enumerate(ids):
                        if e<0:
                            continue
                        positions=[i for i,v in enumerate(ids) if v==e]
                        prior=sum(i<anchor for i in positions)
                        if prior%16==0:
                            got[anchor]=(e,positions[prior:prior+16])
                self.assertEqual(sorted(i for _,rr in got.values() for i in rr),
                                 [i for i,v in enumerate(ids) if v>=0])
                for anchor,(e,rr) in got.items():
                    self.assertEqual(anchor,rr[0])
                    self.assertLessEqual(len(rr),16)
                    self.assertTrue(all(ids[i]==e for i in rr))

    def test_balanced_split_tiles(self):
        for k,bk,sk in itertools.product(range(64,8193,64),(32,64,128),(1,2,4,8)):
            tiles=(k+bk-1)//bk
            if sk>tiles:
                continue
            base,rem=divmod(tiles,sk)
            ranges=[]
            for split in range(sk):
                start=split*base+min(split,rem)
                end=start+base+int(split<rem)
                ranges.append(list(range(start,end)))
            self.assertEqual(list(itertools.chain.from_iterable(ranges)),list(range(tiles)))
            lengths=list(map(len,ranges))
            self.assertGreater(min(lengths),0)
            self.assertLessEqual(max(lengths)-min(lengths),1)

    def test_tuning_requires_complete_gain_and_ptx(self):
        cfg=[32,64,2,2,4]
        coverage=dict(shapes=[[512,256]],rows=[1,5],qdq=[False],
                      modes=["tp"],routing=["shared"],experts=64,topk=16,configs=[cfg])
        def record(m):
            return dict(k=512,n=256,m=m,qdq=False,mode="tp",routing="shared",
                        experts=64,topk=16,config=cfg,mma_ptx=True,
                        max_relative_error=.01,cold_selected_bytes=96*2**20,
                        stock_hot_us=10,vector_hot_us=9,mma_hot_us=7,
                        stock_cold_us=20,vector_cold_us=18,mma_cold_us=14)
        report=dict(schema=1,status="mma_component_checks_passed",coverage=coverage,
                    results=[record(1),record(5)])
        self.assertEqual(select(report)["cases"],2)
        report["results"][1]["mma_cold_us"]=19
        self.assertIsNone(select(report))
        report["results"]=[record(1)]
        self.assertIsNone(select(report))
        report["results"]=[record(1),dict(record(5),mma_ptx=False)]
        with self.assertRaises(ValueError):
            select(report)


if __name__=="__main__":
    unittest.main()
