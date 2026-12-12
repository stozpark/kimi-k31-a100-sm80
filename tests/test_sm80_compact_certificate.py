"""CPU execution of extracted Triton certificate bodies; not a GPU test."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

OPS = Path(__file__).resolve().parents[1] / "overlay/vllm/v1/attention/ops"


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
    assert np.all((active >= 0) & (active < ptr.data.size)), "unmasked invalid address"
    return offsets, valid


def load(ptr, mask=True, other=0):
    offsets, valid = locations(ptr, mask)
    out = np.full(offsets.shape, other, dtype=ptr.data.dtype)
    out[valid] = ptr.data[offsets[valid]]
    return out


def store(ptr, value, mask=True):
    offsets, valid = locations(ptr, mask)
    ptr.data[offsets[valid]] = np.broadcast_to(value, offsets.shape)[valid]


class Extract(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node.decorator_list = []
        for arg in node.args.args:
            arg.annotation = None
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            return ast.copy_location(ast.Call(func=ast.Name(id="convert", ctx=ast.Load()),
                args=[node.func.value, *node.args], keywords=node.keywords), node)
        return node


def extracted():
    tl = SimpleNamespace(int32=np.int32, int64=np.int64, uint32=np.uint32,
        pointer_type=lambda t: t, load=load, store=store, minimum=np.minimum,
        maximum=np.maximum, where=np.where, full=np.full, min=np.min,
        arange=lambda a,b: np.arange(a,b,dtype=np.int32),
        sum=lambda a,axis: np.sum(a, axis=axis, dtype=np.asarray(a).dtype),
        sort=lambda a,descending=False: np.sort(a),
        gather=lambda a,i,axis: np.take_along_axis(a,i,axis=axis))
    ns = dict(tl=tl, convert=convert)
    for filename, names in (
        ("sm80_context_merge_fused.py", ("_order", "_is_nan")),
        ("sm80_prefill_shard_kernels.py", ("threshold_dynamic", "_scan_dynamic",
            "_finish_dynamic", "_scan_compact", "_finish_compact")),
    ):
        tree = ast.parse((OPS/filename).read_text())
        nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(nodes) == len(names)
        tree = Extract().visit(ast.Module(body=nodes,type_ignores=[]))
        exec(compile(ast.fix_missing_locations(tree),filename,"exec"),ns)
    return ns


def simulate(ns, scores, ends, ids):
    tl = ns["tl"]
    rows,width = scores.shape
    k = ids.shape[1]
    tiles = (width+4095)//4096
    bucket = 1 << (tiles-1).bit_length()
    pivot = np.empty(rows,np.float32)
    bad = np.empty(rows,bool)
    old = np.full((rows,tiles,3),-1,np.int32)
    new = np.full((rows,tiles),2**31-1,np.int32)
    a,b = np.empty(rows,bool),np.empty(rows,bool)
    for row in range(rows):
        tl.program_id = lambda dim,r=row: np.int32(r)
        ns["threshold_dynamic"](Ptr(scores),Ptr(ends),Ptr(ids),Ptr(pivot),Ptr(bad),width,k)
        for tile in range(tiles):
            tl.program_id = lambda dim,r=row,t=tile: np.int32(r if dim==0 else t)
            ns["_scan_dynamic"](Ptr(scores),Ptr(ends),Ptr(pivot),Ptr(ids),Ptr(old),width,tiles,k,4096)
            ns["_scan_compact"](Ptr(scores),Ptr(ends),Ptr(pivot),Ptr(bad),Ptr(new),width,tiles,k,4096)
        tl.program_id = lambda dim,r=row: np.int32(r)
        ns["_finish_dynamic"](Ptr(old),Ptr(ends),Ptr(bad),Ptr(a),tiles,k,bucket)
        ns["_finish_compact"](Ptr(new),Ptr(ends),Ptr(bad),Ptr(b),tiles,k,bucket)
        if bad[row] or ends[row] <= k:
            assert np.all(new[row] == 0)
        else:
            assert old[row,:,2].sum() == k
            expected = np.where(old[row,:,1]>0,-(width+1),old[row,:,0])
            np.testing.assert_array_equal(new[row],expected)
    assert np.all(new != 2**31-1)
    np.testing.assert_array_equal(a,b)
    return b


def oracle(scores,ends,ids):
    flags = []
    k = ids.shape[1]
    for s,n,i in zip(scores,ends,ids):
        if not 0 <= n <= len(s):
            flags.append(True); continue
        live = s[:n]
        valid = i[(i>=0)&(i<n)]
        malformed = (np.any(i< -1) or np.any(i>=n) or len(valid)!=min(k,n)
                     or len(np.unique(valid))!=len(valid))
        if malformed or np.isnan(live).any():
            flags.append(True); continue
        flags.append(n>k and np.count_nonzero(live>=live[valid].min())!=k)
    return np.asarray(flags,dtype=bool)


def selected(scores,ends,k):
    ids = np.full((len(ends),k),-1,np.int32)
    for row,n in enumerate(ends):
        n = min(max(0,n),scores.shape[1]); take = min(k,n)
        if take:
            ids[row,:take] = np.argsort(scores[row,:n])[-take:]
    return ids


class CompactCertificate(unittest.TestCase):
    def check(self,scores,ends,ids):
        np.testing.assert_array_equal(simulate(self.ns,scores,ends,ids),oracle(scores,ends,ids))
        self.checked += len(ends)

    def setUp(self):
        self.ns = extracted()
        self.checked = 0

    def test_adversarial_long_rows(self):
        k = 2048
        for width in (4096,4097,8191,8192,8193,32771,75481,150953,262144,1048576):
            n = width-3
            ends = np.array([0,17,k,n,n,n,n,n,n,n,n,n,n,-1,width+1,n,n,n],np.int32)
            scores = np.tile(np.arange(width,dtype=np.float32),(len(ends),1))
            ids = selected(scores,ends,k)
            cutoff = n-k
            scores[4,cutoff-1] = scores[4,cutoff]
            ids[5,0] = ids[5,1]
            ids[6,0] = 0
            scores[7,0] = np.nan
            scores[8,n] = np.nan
            scores[9].fill(-1)
            scores[9,cutoff-1:cutoff+1] = [-0.,0.]
            scores[9,cutoff+1:n] = np.arange(1,k,dtype=np.float32)
            ids[10,0] = -2
            scores[11,0] = -np.inf
            scores[11,n-1] = np.inf
            scores[12].fill(-1)
            scores[12,cutoff-1:cutoff+1].view(np.uint32)[:] = [0x80000001,1]
            scores[12,cutoff+1:n] = np.arange(1,k,dtype=np.float32)
            scores[15,0] = np.nan; scores[15,n-1] = np.nan
            scores[16].fill(np.nan)
            ids[17,0] = -1
            self.check(scores,ends,ids)
        self.assertEqual(self.checked,180)

    def test_random_ragged_and_bad_ids(self):
        rng = np.random.default_rng(20261212)
        for width in (1,7,8,9,31,65,4095,4096,4097,8193):
            for k in (1,8,32):
                for _ in range(8):
                    rows=12
                    scores=rng.integers(-20,21,(rows,width)).astype(np.float32)
                    ends=rng.integers(0,width+1,rows,dtype=np.int32)
                    ids=selected(scores,ends,k)
                    scores[0,0]=np.nan
                    ids[1,0]=width+1
                    ids[2,0]=-2
                    if k>1:
                        ids[3,1]=ids[3,0]
                    ends[4]=-1; ends[5]=width+1
                    self.check(scores,ends,ids)
        self.assertEqual(self.checked,2880)

    def test_signed_count_bounds(self):
        # A tile's signed int32 reduction cannot overflow, and at least
        # one NaN outweighs all other positive elements in that tile.
        block=4096
        for nan in range(1,block+1):
            value=-(block+1)*nan+(block-nan)
            self.assertLess(value,0)
            self.assertGreaterEqual(value,-2**31)
        for width in (1,4096,4097,1048576,2**30-1):
            tiles=(width+block-1)//block
            self.assertLessEqual(tiles,2**18)
            self.assertGreaterEqual(-tiles*(width+1),-2**63)
            self.assertLess(-(width+1)+width,0)


if __name__ == "__main__":
    unittest.main()
