"""Run isolated upstream functions without importing a built vLLM extension."""
import ast
import math
import sys
import tempfile
import runpy
from pathlib import Path

import torch
import triton

root = Path(sys.argv[1]).resolve()
ops = "vllm/v1/attention/ops/"
ling = "vllm/models/bailing_v3/nvidia/ops/"


def extract(path, names):
    src = (root / path).read_text()
    nodes = {node.name: node for node in ast.parse(src).body
             if isinstance(node, ast.FunctionDef)}
    result = []
    for name in names.split():
        fn = nodes[name]
        start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        result.extend(src.splitlines()[start-1:fn.end_lineno])
    return "\n".join(result) + "\n"


code = """import torch, triton, pytest
import triton.language as tl
"""
code += extract(ops + "common.py", "e4m3_uint8_to_f32 f32_to_e4m3_uint8")
code += extract(ling + "csa_decode.py", "_hadamard_fp8_kernel _score_paged_keys")
code += extract(ops + "triton_mla_sparse.py",
                "_triton_mla_sparse_fwd_kernel _triton_mla_sparse_splitk_kernel "
                "_triton_mla_sparse_reduce_kernel")
code += extract(ling + "csa.py", "csa_dense_indices csa_select_tokens pool_csa_keys "
                "csa_ring_tail csa_pool_chunk csa_chunk_positions "
                "gather_csa_keys store_csa_index_keys csa_block_scores")
code += extract("tests/models/bailing_v3/test_csa.py",
                "test_csa_chunk_matches_one_shot_across_ring_wrap "
                "test_csa_select_tokens_dense_sparse_and_padding")
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "isolated.py"
    src.write_text(code)
    funcs = runpy.run_path(str(src))


def compile_kernel(name, args, constants, stages=1):
    from triton.backends.compiler import GPUTarget
    fn = funcs[name]
    types = args.split() + ["constexpr"] * len(constants)
    signature = dict(zip(fn.arg_names, types, strict=True))
    consts = dict(zip(fn.arg_names[len(args.split()):], constants, strict=True))
    src = triton.compiler.ASTSource(fn, signature=signature, constexprs=consts)
    obj = triton.compile(src, target=GPUTarget("cuda", 80, 32),
                         options={"num_warps": 4, "num_stages": stages})
    assert ".target sm_80" in obj.asm["ptx"] and obj.asm["cubin"]
    assert obj.metadata.shared <= 163840
    print(name, "sm_80 cubin bytes", len(obj.asm["cubin"]), "shared", obj.metadata.shared)


def offline():
    compile_kernel("_hadamard_fp8_kernel", "*bf16 *u8 *fp32", [128, True], 3)
    compile_kernel("_score_paged_keys", "*u8 *fp32 *i64 *i32 *i1 *i32 *u8 *fp32 *fp32",
                   [4096,128,1,32,1,128,8448,132,2112,33,4,64,128,32,32,2048,64,0,True], 3)
    common = "*bf16 *bf16 *i32 "
    dims = [8,512,64,16,32]
    compile_kernel("_triton_mla_sparse_fwd_kernel",
                   common + "*bf16 *bf16 " + "i64 "*7 + "i32 i32 fp32",
                   dims + [False, math.log(2)])
    compile_kernel("_triton_mla_sparse_splitk_kernel",
                   common + "*fp32 *fp32 " + "i64 "*9 + "i32 i32 i32 fp32", dims)
    compile_kernel("_triton_mla_sparse_reduce_kernel",
                   "*fp32 *fp32 *bf16 *bf16 " + "i64 "*8, [8,512,False,math.log(2)])


def cpu():
    for case in [(4,4,7),(4,16,11),(3,4,5),(5,8,9),(4,16,12)]:
        funcs["test_csa_chunk_matches_one_shot_across_ring_wrap"](*case)
    funcs["test_csa_select_tokens_dense_sparse_and_padding"]()
    print("PASS 5 ring wraps and signed zero / tie / padding")
    lengths = [0,1,2047,2048,2049,2050,2051,2052,2053,8191,8192]
    torch.manual_seed(7)
    logits = torch.randint(-50,51,(len(lengths),2048)).float()
    out = torch.full((len(lengths),2176),-1,dtype=torch.int32)
    out[:,:2051] = funcs["csa_select_tokens"](logits,torch.tensor(lengths),4,2048)
    for n, row, scores in zip(lengths,out,logits.tolist()):
        chosen = sorted(range(n//4), key=lambda i: -scores[i])[:512]
        tokens = [4*i+j for i in sorted(chosen) for j in range(4)]
        tokens.extend(range(n//4*4,n))
        assert row.tolist() == tokens + [-1]*(2176-len(tokens)), n
    print("PASS 11 visibility lengths, 2176-wide physical buffer")
    cache = torch.zeros((3,64,1,132),dtype=torch.uint8)
    x = torch.randn(128,128).to(torch.float8_e4m3fn)
    scales = torch.rand(128)
    slots = torch.arange(128).roll(64)+64
    funcs["store_csa_index_keys"](cache,slots,x,scales)
    k,s = funcs["gather_csa_keys"](cache,torch.tensor([2,1]),64,128,128)
    assert torch.equal(k.float(),x.float()) and torch.equal(s,scales)
    print("PASS page permutation and packed FP8 cache roundtrip")


def interpret():
    # Run original JIT functions on CPU via Triton's interpreter.
    from triton.runtime.interpreter import InterpretedFunction
    assert isinstance(funcs["_hadamard_fp8_kernel"], InterpretedFunction)
    torch.manual_seed(77)
    x = torch.randn(4,128).bfloat16()
    x[0].zero_()
    x[1] *= 0.0001
    q = torch.empty_like(x,dtype=torch.uint8)
    s = torch.empty(4)
    funcs["_hadamard_fp8_kernel"][(4,)](x,q,s,128,True)
    h = torch.ones(1,1)
    for _ in range(7):
        h = torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)])
    ref = (x.float() @ h / math.sqrt(128)).bfloat16().float()
    scale = (ref.abs().amax(1).clamp_min(1e-4)/448).log2().ceil().exp2()
    torch.testing.assert_close(s,scale,atol=0,rtol=0)
    refq = (ref/scale[:,None]).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(q,refq), (q!=refq).sum()
    print("PASS Hadamard cache encoding and UE8M0 scales")
    query = torch.randn(1,32,128).to(torch.float8_e4m3fn)
    keys = torch.randn(3,64,128).to(torch.float8_e4m3fn)
    w = torch.randn(1,32)
    scales = torch.rand(3,64)
    table = torch.tensor([[2,1]],dtype=torch.int32)
    scores = torch.empty(1,128)
    funcs["_score_paged_keys"][(1,2)](
        query.view(torch.uint8),w,torch.tensor([511]),torch.tensor([0],dtype=torch.int32),
        torch.tensor([True]),table,keys.view(torch.uint8),scales,scores,
        4096,128,1,32,1,2,8192,128,64,1,4,64,128,32,32,128,64,0,True)
    expected = funcs["csa_block_scores"](query,keys.float()[[2,1]].reshape(128,128),w)
    torch.testing.assert_close(scores,expected*scales[[2,1]].flatten(),atol=1e-4,rtol=1e-5)
    print("PASS paged QK scores vs PyTorch")


    # The CPU interpreter represents BF16 dot inputs as raw uint16. Use the
    # kernel's FP16 specialization for numerical checks and compile BF16 above.
    query = torch.randn(2,8,576).half()
    kv = torch.randn(79,576).half()
    idx = torch.full((2,2176),-1,dtype=torch.int32)
    idx[0,32:104] = torch.arange(72)
    idx[0,104] = 79
    out = torch.empty(2,8,512,dtype=query.dtype)
    scale = 192**-0.5
    funcs["_triton_mla_sparse_fwd_kernel"][(2,1)](
        query,kv,idx,out,out,4608,576,576,2176,4096,512,0,79,2176,
        scale*math.log2(math.e),8,512,64,16,32,False,math.log(2))
    ref = (query[0].float() @ kv[:72].float().T * scale).softmax(-1) @ kv[:72,:512].float()
    torch.testing.assert_close(out[0].float(),ref,atol=0.001,rtol=0.002)
    assert torch.count_nonzero(out[1]) == 0
    print("PASS FP16 sparse MLA vs PyTorch, 8 heads, padding and invalid indices")


if __name__ == "__main__":
    cpu()
    if "--interpret" in sys.argv:
        interpret()
    else:
        offline()
