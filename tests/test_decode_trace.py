import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from decode_trace import category, connect, inspect, report_node, report, sweep


def fixture(path, lanes=8, mixed=False, missing=False):
    with sqlite3.connect(path) as db:
        db.executescript('''CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
          CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,globalPid INTEGER,demangledName INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,deviceId INTEGER,globalPid INTEGER);
          CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);''')
        db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'void marlin_moe_wna16::Marlin<int>()'),(2,'ncclDevKernel_SendRecv'),(3,'opaque_kernel'),(4,'execute_context_0(0)_generation_1(5)')])
        for d in range(lanes):
            pid=(100+d)<<24
            db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)',[(0,40,d,pid,1),(20,70,d,pid,2),(80,100,d,pid,3)])
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?)',(85,95,d,pid))
            if missing and d==0: continue
            db.executemany('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)',[(11,19,pid+1,None,4),(42,48,pid+1,'execute_5_context_0(sq0sk0sqsq0sqsk0)_generation_1(sq5sk4096sqsq25sqsk20480)',None)])
            if mixed and d==0:
                db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)',(51,54,pid+1,'execute_context_1(16)_generation_0(0)',None))


class Trace(unittest.TestCase):
    def test_union_conserves_and_clips(self):
        rows=[(0,40,0,0,'a','a'),(20,70,0,0,'b','b'),(80,100,0,0,'x','x'),(85,95,0,0,'copy','copy')]
        r=sweep(rows,10,90)
        self.assertAlmostEqual(r['captured_busy_ms'],70/1e6)
        self.assertAlmostEqual(r['no_captured_activity_ms'],10/1e6)
        self.assertAlmostEqual(r['cross_category_overlap_ms'],25/1e6)
        self.assertAlmostEqual(r['categories']['a']['exclusive_ms'],10/1e6)
        self.assertEqual(r['boundary_clipped_events'],3)

    def test_same_category_overlap_not_double_counted(self):
        rows=[(1,9,0,0,'a','a'),(4,12,0,0,'a','a')]
        r=sweep(rows,0,15)
        self.assertEqual(r['categories']['a']['summed_ms'],16/1e6)
        self.assertEqual(r['categories']['a']['union_ms'],11/1e6)
        self.assertEqual(r['same_category_parallel_ms'],5/1e6)
        self.assertEqual(r['cross_category_overlap_ms'],0)

    def test_names_do_not_guess_unknown(self):
        self.assertEqual(category('void marlin_moe_wna16::Marlin<int>()'),'moe_marlin')
        self.assertEqual(category('ncclDevKernel_SendRecv'),'nccl_p2p')
        self.assertEqual(category('void marlin::Marlin<int>()'),'dense_marlin')
        self.assertEqual(category('unrelated_gemm'),'unclassified')

    def test_sqlite_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); nodes=[]
            for n in range(3):
                p=root/f'node{n}.sqlite'; fixture(p)
                nodes.append(dict(node=n,sqlite=p.name,start_ns=10,end_ns=90))
            original=p.read_bytes()
            i=inspect(p)
            self.assertEqual(len(i['lanes']),8)
            self.assertEqual(len(i['iterations']),16)
            d=report(dict(tp=8,pp=3,nodes=nodes),root)
            self.assertEqual(d['status'],'DIAGNOSTIC_ONLY')
            self.assertEqual(sum(len(n['lanes']) for n in d['nodes']),24)
            self.assertEqual(d['nodes'][0]['lanes'][0]['complete_decode_enqueue_ranges'],2)
            self.assertEqual(p.read_bytes(),original)
            with connect(p) as db,self.assertRaises(sqlite3.OperationalError): db.execute('CREATE TABLE bad(x)')
            with self.assertRaises(ValueError): report(dict(tp=8,pp=4,nodes=nodes),root)
            nodes[0]['sqlite']=nodes[1]['sqlite']
            with self.assertRaises(ValueError): report(dict(tp=8,pp=3,nodes=nodes),root)

    def test_reject_missing_or_mixed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            for j,opts in enumerate((dict(lanes=7),dict(mixed=True),dict(missing=True))):
                p=Path(tmp)/f'{j}.sqlite';fixture(p,**opts)
                with self.assertRaises(ValueError): report_node(p,10,90,8)
            p=Path(tmp)/'empty.sqlite'
            sqlite3.connect(p).close()
            with self.assertRaises(ValueError): inspect(p)

if __name__=='__main__': unittest.main()
