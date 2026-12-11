"""CPU metadata parity and extracted Akk store geometry; no Triton execution."""
import ast
from dataclasses import replace
from pathlib import Path
import random
import unittest

import numpy as np
import torch
from vllm.models.kimi_k3.nvidia.ops.sm80_kda_prefill_plan import (
    PrefillPlan, build_plan, host_plan, unpack_plan,
)


class Metadata(unittest.TestCase):
    def test_exact_stock_values_and_dtypes(self):
        rng = random.Random(2027)
        lengths = [1, 16, 17, 63, 64, 65, 127, 128, 129, 4096, 8192, 1048576]
        lengths += [rng.randint(1, 1048576) for _ in range(300)]
        for dtype in (torch.int32, torch.int64):
            for t in lengths:
                cu = torch.tensor([0,t],dtype=dtype)
                counts = ((cu[1:]-cu[:-1]+63)//64).tolist()
                ids = torch.cat([torch.arange(n) for n in counts])
                expected = torch.stack([ids.eq(0).cumsum(0)-1,ids],1).to(dtype)
                offsets = torch.cat([cu.new_zeros(1),(cu[1:]-cu[:-1]+63)//64]).cumsum(-1)
                a,b = host_plan(cu,t)
                self.assertTrue(torch.equal(a,expected) and a.dtype==expected.dtype)
                self.assertTrue(torch.equal(b,offsets) and b.dtype==offsets.dtype)
                self.assertTrue(a.is_contiguous() and b.is_contiguous())

    def test_bad_host_metadata(self):
        for cu,t in (([0,0],0),([1,10],10),([0,9],10),([0,5,10],10),([0,-1],-1)):
            self.assertIsNone(host_plan(torch.tensor(cu),t))
        self.assertIsNone(host_plan(torch.tensor([0.,10.]),10))
        self.assertIsNone(host_plan(torch.tensor([0,2**31]),2**31))

    def test_unpack_identity_and_guard(self):
        cu=torch.tensor([0,65],dtype=torch.int32)
        a,b=host_plan(cu,65)
        q=torch.empty(1,65,4,128)
        plan=PrefillPlan(cu,65,a,b,True)
        self.assertEqual(unpack_plan(None,q,cu,-5.,64),(None,None,False))
        self.assertEqual(unpack_plan(plan,q,cu,None,64),(None,None,False))
        x,y,z=unpack_plan(plan,q,cu,-5.,64)
        self.assertIs(x,a); self.assertIs(y,b); self.assertTrue(z)
        for bad,c,l in ((plan,cu.clone(),64),(plan,cu,32),
                        (replace(plan,tokens=64),cu,64),
                        (replace(plan,indices=a.long()),cu,64),
                        (replace(plan,offsets=b.int()),cu,64)):
            with self.assertRaises(RuntimeError): unpack_plan(bad,q,c,-5.,l)

    def test_disabled_and_cpu_build(self):
        cu=torch.tensor([0,65])
        self.assertIsNone(build_plan('off',cu,cu,65))
        self.assertIsNone(build_plan('metadata',cu,cu,65))
        with self.assertRaises(ValueError): build_plan('bad',cu,cu,65)


def store_expressions():
    path=Path(__file__).resolve().parents[1]/'overlay/vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk_intra.py'
    tree=ast.parse(path.read_text())
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='chunk_kda_fwd_kernel_inter_solve_fused')
    assigns={}
    old=[]; new=[]
    def store(x):
        return isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and ast.unparse(x.value.func)=='tl.store'
    for x in fn.body:
        if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name):
            name=x.targets[0].id
            if name.startswith(('p_Akk','m_A')) and name in {f'p_Akk{i}{j}' for i in range(4) for j in range(i+1)}|{f'm_A{i}' for i in range(4)}:
                assigns[name]=x.value
        if store(x) and ast.unparse(x.value.args[0]).startswith('p_Akk'):
            old.append(x.value)
        if isinstance(x,ast.If) and ast.unparse(x.test)=='COMPLETE_AKK_STORE':
            zero=next(a.value for a in x.body if isinstance(a,ast.Assign) and ast.unparse(a.targets[0])=='z')
            assert ast.unparse(zero.func)=='tl.full' and ast.literal_eval(zero.args[1])==0
            new=[a.value for a in x.body if store(a)]
            assert all(ast.unparse(a.args[1])=='z' for a in new)
    assert len(old)==10 and len(new)==6 and len(assigns)==14
    return assigns,old,new


class StoreCoverage(unittest.TestCase):
    def test_all_live_addresses_written_exactly_once(self):
        assigns,old,new=store_expressions()
        def ev(node,ns): return eval(compile(ast.Expression(node),'<store geometry>','eval'),{'__builtins__':{}},ns)
        for t in list(range(1,130))+[255,256,257,4095,4096,4097]:
            for hv in (1,8):
                # Inspect every final-chunk residue and one full preceding chunk.
                chunks={0,(t-1)//64}
                for chunk in chunks:
                    for head in {0,hv-1}:
                        ns=dict(Akk=head*64,HV=hv,BT=64,BC=16,o_i=np.arange(16))
                        for i in range(4):
                            ns[f'o_c{i}']=chunk*64+i*16+ns['o_i']
                            ns[f'm_tc{i}']=ns[f'o_c{i}']<t
                        for k,x in assigns.items(): ns[k]=ev(x,ns)
                        offsets=[]; upper=[]
                        for call in old+new:
                            addr=ev(call.args[0],ns)
                            mask=ev(next(x.value for x in call.keywords if x.arg=='mask'),ns)
                            values=addr[np.broadcast_to(mask,addr.shape)].tolist()
                            offsets+=values
                            if call in new: upper+=values
                        expected=[(row*hv+head)*64+col for row in range(chunk*64,min(t,(chunk+1)*64)) for col in range(64)]
                        self.assertEqual(sorted(offsets),expected)
                        self.assertEqual(sorted(upper),[a for a in expected if (a%64)//16>((a//(hv*64))%64)//16])


if __name__=='__main__':
    unittest.main()
