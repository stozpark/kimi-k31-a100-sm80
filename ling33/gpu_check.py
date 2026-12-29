"""One-GPU check on SM80 with the installed vLLM, no model weights."""
from types import SimpleNamespace

import torch
from vllm.models.bailing_v3.nvidia.ops.csa import (
    _hadamard, csa_block_scores, store_csa_index_keys,
)
from vllm.models.bailing_v3.nvidia.ops.csa_decode import (
    hadamard_quant_128, score_decode_keys,
)
from vllm.v1.attention.ops.triton_mla_sparse import triton_mla_sparse_fwd

assert torch.cuda.get_device_capability() == (8, 0)
torch.manual_seed(77)
torch.set_default_device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
x = torch.randn(1,32,128,dtype=torch.bfloat16)
q, s = hadamard_quant_128(x)
ref = _hadamard(x).float()
scales = (ref.abs().amax(-1).clamp_min(1e-4)/448).log2().ceil().exp2()
torch.testing.assert_close(s, scales, atol=0, rtol=0)
expected = (ref/scales[...,None]).to(torch.float8_e4m3fn)
assert torch.equal(q.view(torch.uint8),expected.view(torch.uint8))
cache = torch.zeros((3,64,1,132),dtype=torch.uint8)
k, ks = hadamard_quant_128(torch.randn(128,128,dtype=torch.bfloat16))
store_csa_index_keys(cache,torch.arange(128).roll(64)+64,k,ks)
meta = SimpleNamespace(block_table=torch.tensor([[2,1]],dtype=torch.int32),
                       storage_block_size=64)
w = torch.randn(1,32)
actual = score_decode_keys(q,w,cache,torch.tensor([511]),torch.tensor([0],dtype=torch.int32),
                           meta,torch.tensor([True]),4,128)
torch.testing.assert_close(actual,csa_block_scores(q,k,w)*ks,rtol=2e-4,atol=0.005)
print("PASS SM80 codec, packed paged scoring")
q = torch.randn(2,8,576,dtype=torch.bfloat16)
kv = torch.randn(2100,576,dtype=torch.bfloat16)
idx = torch.full((2,2176),-1,dtype=torch.int32)
idx[0,:2051] = torch.arange(2051)
scale = 192**-0.5
ref = (q[0].float() @ kv[:2051].float().T * scale).softmax(-1) @ kv[:2051,:512].float()
for splits in (1,8):
    y,_ = triton_mla_sparse_fwd(q,kv,idx,scale,num_kv_splits=splits)
    torch.testing.assert_close(y[0].float(),ref,rtol=0.02,atol=0.004)
    assert torch.count_nonzero(y[1]) == 0
    print("PASS BF16 sparse MLA, splits",splits)
