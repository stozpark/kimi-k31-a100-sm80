from pathlib import Path
import sys
import unittest
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pp_transport_evidence import ARMS, arm_order, wire_schema, summarize_roundtrips, topology_groups


class PPEvidence(unittest.TestCase):
    def test_balanced_order(self):
        orders=[arm_order(i) for i in range(4)]
        for i in range(4):
            self.assertEqual(set(x[i] for x in orders),set(ARMS))
        edges=Counter((a,b) for order in orders for a,b in zip(order,order[1:]))
        self.assertEqual(len(edges),12)
        self.assertEqual(set(edges.values()),{1})

    def test_wire_matches_reference_arithmetic(self):
        cases=0
        for hidden in (127,128,7168):
            for residual in (1,3,8,12):
                for aux in (0,1,4):
                    for rows in range(1,9):
                        for tp in (8,16):
                            for odd in (False,True):
                                x=wire_schema(rows,hidden,residual,aux,tp,odd)
                                counts=[rows*hidden,rows*hidden*residual]+[rows*hidden]*aux
                                sizes=[2]*len(counts)
                                if odd:
                                    counts.append(rows*3);sizes.append(4)
                                expected=[n*b//tp if n%tp==0 else n*b for n,b in zip(counts,sizes)]
                                self.assertEqual(x['direct_wire_bytes_per_lane'],sum(expected))
                                self.assertEqual(x['packed_wire_bytes_per_lane'],sum(((v+15)//16)*16 for v in expected))
                                self.assertEqual(x['direct_tp_gathers'],sum(n%tp==0 for n in counts))
                                self.assertEqual(x['receiver_copy_bytes_stock'],sum(n*b for n,b in zip(counts,sizes)))
                                cases+=1
        self.assertEqual(cases,1152)

    def test_factorial_paired_deltas(self):
        ms=dict(zip(ARMS,(8.,6.,7.,4.)))
        records=[dict(repeat=r,arm=a,rank_ms=[ms[a]-.5,ms[a]]) for r in range(4) for a in arm_order(r)]
        x=summarize_roundtrips(records,4,2)
        self.assertEqual(x['median_max_rank_ms'],ms)
        self.assertEqual(x['median_paired_delta_ms'],dict(transport_delta_normal_ms=-2.,transport_delta_packed_ms=-3.,broadcast_delta_stock_ms=-1.,broadcast_delta_static_ms=-2.,interaction_ms=-1.))
        with self.assertRaises(ValueError): summarize_roundtrips(records[:-1],4,2)
        bad=[dict(r) for r in records]; bad[0]['rank_ms']=[float('nan'),1.]
        with self.assertRaises(ValueError): summarize_roundtrips(bad,4,2)
        bad=[dict(r) for r in records]; bad[0]['arm']=bad[1]['arm']
        with self.assertRaises(ValueError): summarize_roundtrips(bad,4,2)

    def test_topology(self):
        for pp in (3,4):
            nodes,edges=topology_groups(pp)
            self.assertEqual([i for node in nodes for i in node],list(range(8*pp)))
            self.assertEqual(len(edges),pp-1)
            for n,edge in enumerate(edges):
                self.assertEqual(len(edge),8)
                self.assertEqual([a for a,b in edge],list(nodes[n]))
                self.assertEqual([b for a,b in edge],list(nodes[n+1]))
        with self.assertRaises(ValueError): topology_groups(2)

if __name__=='__main__': unittest.main()
