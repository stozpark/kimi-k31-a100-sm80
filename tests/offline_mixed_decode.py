"""Replay production slice assignments plus decode/prefill Triton bodies on CPU."""
import ast
import os
from pathlib import Path
import torch as t
from offline_paged_pair import kernels


def slices():
    path = Path(__file__).resolve().parents[1]/"overlay/vllm/model_executor/layers/sparse_attn_indexer.py"
    tree = ast.parse(path.read_text())
    body = []
    for target, value in (("row_start, row_end","chunk.token_start, chunk.token_end"),
                          ("q_slice","prefill_q[row_start:row_end]"),
                          ("topk_indices","topk_indices_buffer[row_start:row_end, :topk_tokens]"),
                          ("rows","slice(sub, min(sub + dense_rows, q_slice.shape[0]))"),
                          ("tokens","slice(row_start + rows.start, row_start + rows.stop)")):
        def norm(s):
            return ast.dump(ast.parse(s,mode="eval").body)
        found = [node for node in ast.walk(tree) if isinstance(node,ast.Assign)
                 and norm(ast.unparse(node.targets[0]))==norm(target)
                 and ast.dump(node.value)==norm(value)]
        if not found:
            raise RuntimeError("review changed indexer slicing: "+target)
        body.append(found[0])
    return compile(ast.Module(body=body,type_ignores=[]),str(path),"exec")


def run(m):
    from types import SimpleNamespace as NS
    compiled = slices()
    t.manual_seed(341)
    width,page = 193, 96
    for count in range(2,9):
        for decode in (1,5):
            n = count*5
            q = t.randint(0,110,(decode+n+1,32,128),dtype=t.uint8)
            w = t.rand(len(q),32)
            k = t.randint(0,110,(count*width,128),dtype=t.uint8)
            scales = t.rand(len(k))
            result = t.full((len(q),width),-13.)
            def dense(queries,keys,sc,weights,starts,ends,output):
                m._paired[((len(queries)+1)//2,2)](queries,keys,sc,weights,starts,ends,output,
                    4096,128,128,1,32,1,width,len(queries),width,len(keys),2,False)
            gold = result.clone()
            lengths = t.arange(width-4,width+1,dtype=t.int32)
            for i in range(count):
                b = slice(i*width,(i+1)*width)
                r = slice(decode+i*5,decode+i*5+5)
                dense(q[r],k[b],scales[b],w[r],t.zeros_like(lengths),lengths,gold[r])
            ends = t.arange(width-decode+1,width+1,dtype=t.int32)
            dk = t.randint(0,110,(3*page,128),dtype=t.uint8)
            ds = t.rand(len(dk))
            dense(q[:decode],dk,ds,w[:decode],t.zeros_like(ends),ends,gold[:decode])
            table = t.tensor([2,0,1],dtype=t.int32)
            raw = t.full((3,page*132+64),255,dtype=t.uint8)
            raw[table.long(),:page*128] = dk.reshape(3,-1)
            raw[table.long(),page*128:page*132] = ds.view(t.uint8).reshape(3,-1)
            starts = (t.arange(n,dtype=t.int32)//5)*width
            stop = starts+lengths.repeat(count)
            for sub in range(0,n,7):
                env=dict(chunk=NS(token_start=decode,token_end=decode+n),prefill_q=q,
                         topk_indices_buffer=result,topk_tokens=width,sub=sub,dense_rows=7)
                exec(compiled,env)
                r = env["rows"]
                dense(env["q_slice"][r],k,scales,w[env["tokens"]],starts[r],stop[r],env["topk_indices"][r])
            if not (result[:decode]==-13).all():
                raise AssertionError("prefill corrupted decode")
            m._fp8_paged_mqa_logits_kernel[(decode,3)](q[:decode],raw,w[:decode],ends,table,ends,
                result[:decode],4096,128,raw.stride(0),32,1,decode,1,3,1,width,width,3,3,3,1,
                page,decode,32,128,32,128,64,True,False,True,False,t.tensor(page,dtype=t.int32),False,False)
            if not t.equal(result.view(t.int32),gold.view(t.int32)):
                raise AssertionError((count,decode))
    print("14 mixed layouts matched isolated live and sentinel scores")


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("requires TRITON_INTERPRET=1")
    for mod in kernels():
        run(mod)
