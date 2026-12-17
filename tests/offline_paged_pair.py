"""Run with Triton 3.4.0. Use TRITON_INTERPRET=1 for CPU execution, unset for SM80 compilation."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

ops = Path(__file__).resolve().parents[1]/"overlay/vllm/v1/attention/ops"


def kernels():
    # Extract unchanged JIT functions to avoid importing a CUDA vLLM runtime.
    src = "import triton, triton.language as tl\n"
    for file, names in [
        ("common", {"e4m3_uint8_to_f32"}),
        ("mqa_logits_triton", {"_e4m3_to_bf16_exact","_fp8_paged_mqa_logits_kernel"}),
        ("sm80_prefill_key_reuse", {"_decode","_query","_key","_write","_paired","_paged_pair"}),
    ]:
        code = (ops/(file+".py")).read_text()
        for node in ast.parse(code).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                src += "".join(code.splitlines(True)[node.decorator_list[0].lineno-1:node.end_lineno])+"\n"
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"sm80_extracted.py"
        file.write_text(src)
        spec = importlib.util.spec_from_file_location("sm80_extracted",file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        yield mod


def compile_sm80(f):
    from triton.compiler import ASTSource, compile
    from triton.backends.compiler import GPUTarget
    types = ["*u8","*u8","*fp32","*i32","*i32","*fp32"]+["i64"]*6+["i32"]*3+["constexpr"]*2
    for page,single in [(640,True),(640,False),(32,False),(96,False)]:
        src = ASTSource(f,dict(zip(f.arg_names,types,strict=True)),constexprs={"PAGE":page,"SINGLE":single})
        k = compile(src,target=GPUTarget("cuda",80,32),options={"num_warps":4})
        print(page,single,len(k.asm["cubin"]),"bytes",k.asm["ptx"].count("mma.sync"),"mma.sync")


def interpret(_paired,_paged_pair):
    import torch as t
    t.manual_seed(17)
    for page,single in [(640,True),(640,False),(32,False),(96,False)]:
        n=page*2+9
        q=t.randint(0,115,(3,32,128),dtype=t.uint8)
        w=t.randn(3,32)
        starts=t.zeros(3,dtype=t.int32)
        ends=t.tensor([page-1,page+1,n],dtype=t.int32)
        table=t.tensor([2,0,1],dtype=t.int32)
        cache=t.zeros(3,page*132+32,dtype=t.uint8)
        k=t.randint(0,115,(3*page,128),dtype=t.uint8)
        sc=t.rand(3*page)
        cache[table.long(),:page*128]=k.reshape(3,-1)
        cache[table.long(),page*128:page*132]=sc.view(t.uint8).reshape(3,-1)
        a=t.zeros(3,n);b=a.clone()
        _paired[(2,2)](q,k,sc,w,starts,ends,a,4096,128,128,1,32,1,n,3,n,len(k),2,False)
        _paged_pair[(2,2)](q,cache,w,ends,table,b,4096,128,cache.stride(0),32,1,n,3,n,2,page,single)
        if not t.equal(a.view(t.int32),b.view(t.int32)):
            raise RuntimeError("dense and paged results differ")
        print(page,single,'OK')


if __name__ == "__main__":
    for mod in kernels():
        if os.environ.get("TRITON_INTERPRET") == "1":
            interpret(mod._paired,mod._paged_pair)
        else:
            compile_sm80(mod._paged_pair)
