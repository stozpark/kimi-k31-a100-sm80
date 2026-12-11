"""CPU execution of extracted Triton kernel bodies with a NumPy TL subset.

This checks integer semantics and masked addresses, not Triton compilation,
GPU scheduling, GPU numerical behavior, or performance.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

OPS = Path(__file__).resolve().parents[1] / 'overlay/vllm/v1/attention/ops'


class Ptr:
    def __init__(self, data, offset=0):
        self.data = data.reshape(-1)
        self.offset = np.asarray(offset, dtype=np.int64)

    def __add__(self, value):
        return Ptr(self.data, self.offset + value)


def convert(x, dtype, bitcast=False):
    if isinstance(x, Ptr):
        return Ptr(x.data.view(dtype), x.offset)
    a = np.asarray(x)
    return a.view(dtype) if bitcast else a.astype(dtype)


def locations(ptr, mask):
    offsets, valid = np.broadcast_arrays(ptr.offset, np.asarray(mask, dtype=bool))
    active = offsets[valid]
    assert np.all((active >= 0) & (active < ptr.data.size)), 'unmasked invalid address'
    return offsets, valid


def load(ptr, mask=True, other=0):
    offsets, valid = locations(ptr, mask)
    out = np.full(offsets.shape, other, dtype=ptr.data.dtype)
    out[valid] = ptr.data[offsets[valid]]
    return out


def store(ptr, value, mask=True):
    offsets, valid = locations(ptr, mask)
    values = np.broadcast_to(value, offsets.shape)
    ptr.data[offsets[valid]] = values[valid]


class Extract(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node.decorator_list = []
        node.returns = None
        for arg in node.args.args + node.args.kwonlyargs:
            arg.annotation = None
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'to':
            return ast.copy_location(ast.Call(func=ast.Name(id='convert', ctx=ast.Load()),
                args=[node.func.value, *node.args], keywords=node.keywords), node)
        return node


def extracted():
    tl = SimpleNamespace(int32=np.int32, int64=np.int64, uint32=np.uint32,
                         pointer_type=lambda t:t, load=load, store=store,
                         minimum=np.minimum, maximum=np.maximum, where=np.where,
                         arange=lambda a,b:np.arange(a,b,dtype=np.int32),
                         sum=lambda a,axis:np.sum(a,axis=axis,dtype=np.int32),
                         min=np.min, sort=lambda a,descending=False:np.sort(a),
                         gather=lambda a,i,axis:np.take_along_axis(a,i,axis=axis),
                         full=np.full)
    ns=dict(tl=tl,convert=convert)
    for filename,names in (
        ('sm80_context_merge_fused.py',('_order','_is_nan')),
        ('sm80_prefill_shard_kernels.py',('threshold','threshold_dynamic','_scan_dynamic','_finish_dynamic')),
    ):
        tree=ast.parse((OPS/filename).read_text())
        nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
        assert len(nodes)==len(names)
        tree=Extract().visit(ast.Module(body=nodes,type_ignores=[]))
        exec(compile(ast.fix_missing_locations(tree),filename,'exec'),ns)
    return ns


def simulate(scores,ends,ids):
    ns=extracted(); tl=ns['tl']
    rows,width=scores.shape; k=ids.shape[1]
    tiles=(width+4095)//4096; bucket=1 << (tiles-1).bit_length()
    pivot=np.empty(rows,np.float32); bad=np.empty(rows,bool)
    old_pivot=np.empty_like(pivot); old_bad=np.empty_like(bad)
    partial=np.full((rows,tiles,3),-1,np.int32); flags=np.empty(rows,bool)
    for row in range(rows):
        tl.program_id=lambda dim,r=row:np.int32(r)
        common=[Ptr(scores),Ptr(ends),Ptr(ids)]
        ns['threshold'](*common,Ptr(old_pivot),Ptr(old_bad),width,k)
        ns['threshold_dynamic'](*common,Ptr(pivot),Ptr(bad),width,k)
        for tile in range(tiles):
            tl.program_id=lambda dim,r=row,t=tile:np.int32(r if dim==0 else t)
            ns['_scan_dynamic'](Ptr(scores),Ptr(ends),Ptr(pivot),Ptr(ids),Ptr(partial),width,tiles,k,4096)
        tl.program_id=lambda dim,r=row:np.int32(r)
        ns['_finish_dynamic'](Ptr(partial),Ptr(ends),Ptr(bad),Ptr(flags),tiles,k,bucket)
    assert np.array_equal(pivot.view(np.int32),old_pivot.view(np.int32))
    assert np.array_equal(bad,old_bad)
    assert np.all(partial>=0), 'not all tile statistics written'
    return flags


def oracle(scores,ends,ids):
    flags=[]
    k=ids.shape[1]
    for s,n,i in zip(scores,ends,ids):
        if not 0<=n<=len(s):
            flags.append(True); continue
        live=s[:n]
        valid=i[(i>=0)&(i<n)]
        malformed=(np.any(i< -1) or np.any(i>=n)
                   or len(valid)!=min(k,n) or len(np.unique(valid))!=len(valid))
        if malformed or np.isnan(live).any():
            flags.append(True); continue
        flags.append(n>k and np.count_nonzero(live>=live[valid].min())!=k)
    return np.asarray(flags,dtype=bool)


def fixture(width,k):
    n=width-3
    ends=np.array([0,17,k,n,n,n,n,n,n,n,n,n,n,-1,width+1],np.int32)
    scores=np.tile(np.arange(width,dtype=np.float32),(len(ends),1))
    ids=np.full((len(ends),k),-1,np.int32)
    for row,count in enumerate(ends):
        count=max(0,min(count,width)); take=min(k,count)
        ids[row,:take]=np.arange(count-take,count,dtype=np.int32)
    cutoff=n-k
    scores[4,cutoff-1]=scores[4,cutoff]
    ids[5,0]=ids[5,1]; ids[6,0]=0
    scores[7,0]=np.nan; scores[8,n]=np.nan
    scores[9].fill(-1); scores[9,cutoff-1]=-0.; scores[9,cutoff]=0.
    scores[9,cutoff+1:n]=np.arange(1,k,dtype=np.float32)
    ids[10,0]=-2
    scores[11,0]=-np.inf; scores[11,n-1]=np.inf
    scores[12].fill(-1)
    scores[12,cutoff-1:cutoff+1].view(np.uint32)[:]=[0x80000001,1]
    scores[12,cutoff+1:n]=np.arange(1,k,dtype=np.float32)
    return scores,ends,ids


class DynamicCertificate(unittest.TestCase):
    def check(self,args):
        actual=simulate(*args); expected=oracle(*args)
        np.testing.assert_array_equal(actual,expected)
        return actual

    def test_exact_cases(self):
        expected=[False,False,False,False,True,True,True,True,False,True,True,False,False,True,True]
        for w in (4096,4097,8191,8192,8193,32771,75481,150953):
            np.testing.assert_array_equal(self.check(fixture(w,2048)),expected)

    def test_small_rows_and_ragged(self):
        rng=np.random.default_rng(2027)
        for width in (1,7,8,9,63,65,4095,4096,4097,8193):
            k=8; rows=12
            scores=rng.normal(size=(rows,width)).astype(np.float32)
            ends=rng.integers(0,width+1,rows,dtype=np.int32)
            ids=np.full((rows,k),-1,np.int32)
            for i,n in enumerate(ends):
                take=min(k,n)
                ids[i,:take]=np.argsort(scores[i,:n])[-take:] if take else []
            self.check((scores,ends,ids))

    def test_random_wrong_selection_and_nan(self):
        rng=np.random.default_rng(2028)
        for width in (65,4097,8193):
            for _ in range(5):
                k=8; rows=6
                scores=rng.integers(-10,11,(rows,width)).astype(np.float32)
                ends=rng.integers(1,width+1,rows,dtype=np.int32)
                ids=np.full((rows,k),-1,np.int32)
                for i,n in enumerate(ends):
                    take=min(k,n)
                    ids[i,:take]=rng.choice(n,take,replace=False)
                scores[0,0]=np.nan
                ids[1,0]=width+1
                self.check((scores,ends,ids))

    def test_dynamic_specialization_contract(self):
        tree=ast.parse((OPS/'sm80_prefill_shard_kernels.py').read_text())
        fn={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        for name,expected in (('threshold_dynamic',{'width'}),('_scan_dynamic',{'width','tiles'}),('_finish_dynamic',{'tiles'})):
            node=fn[name]
            values=ast.literal_eval(next(k.value for k in node.decorator_list[0].keywords if k.arg=='do_not_specialize'))
            self.assertEqual(set(values),expected)
            for a in node.args.args:
                if a.arg in expected:
                    self.assertIsNone(a.annotation)


if __name__=='__main__':
    unittest.main()
