"""Single-A100 offset-plan, scorer and certificate parity; no checkpoint."""
import math

import torch

from vllm.v1.attention.ops import sm80_context_balance as ref
from vllm.v1.attention.ops import sm80_context_merge_fused as fused
from vllm.v1.attention.ops.sm80_context_plan import plan
from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton as score

K, WORLD = 2048, 8


def eq(a, b, label):
    if not torch.equal(a, b):
        raise AssertionError(label)


def old_plan(lens, batch, n, cap, page, rank, table):
    if lens.ndim == 1:
        ends = (lens[:, None] - torch.arange(n-1, -1, -1, device=lens.device,
                                             dtype=torch.int32)).reshape(-1)
    else:
        ends = lens.reshape(-1)
    ends = ends.clamp(0, cap).contiguous()
    align = math.lcm(page, 64)
    width = ((cap + WORLD*align - 1) // (WORLD*align)) * align
    start, local, pages = ref.balanced_partition(ends, table, width, page, rank, WORLD)
    return ends, start, local, pages, width


def check_plan(lens, batch, n, cap, page, table):
    for rank in range(WORLD):
        a, b, c, _, _ = old_plan(lens,batch,n,cap,page,rank,table)
        x,y,z = plan(lens,batch,n,cap,page,rank,WORLD)
        eq(x,a,"global lengths")
        eq(y,b,"device offset")
        eq(z,c,"local lengths")


def run_pair(q, cache, w, lens, table, cap, indices, rank):
    batch, n = q.shape[:2]
    page = cache.shape[1]
    ends0,start0,local0,pages,width = old_plan(lens,batch,n,cap,page,rank,table)
    ends,start,local = plan(lens,batch,n,cap,page,rank,WORLD)
    a = score(q,cache,w,local0.reshape(batch,n),pages,width,indices)
    b = score(q,cache,w,local.reshape(batch,n),table,width,indices,context_start=start)
    rows = batch*n
    ids = torch.arange(K,device=q.device,dtype=torch.int32).repeat(rows,1)
    # IDs are deliberately not selected by Top-k; compare packet/certificate
    # implementations on identical inputs, including invalid and padded IDs.
    ids[:,0] = -1
    p0 = ref.globalize_packet(fused.pack_indices(a,local0,0,ids),start0)
    p1 = fused.pack_indices(b,ends,start,ids,local_ends=local)
    selected = torch.arange(K,device=q.device,dtype=torch.int32).repeat(rows,1) + start0
    selected[:,0] = -1
    pivot = torch.zeros(rows,dtype=torch.float32,device=q.device)
    bad = torch.zeros(rows,dtype=torch.bool,device=q.device)
    c0 = ref.restore_global_ends(fused.local_certificate(
        a,local0,0,pivot,ref.localize_selected(selected,start0),bad),ends0)
    c1 = fused.local_certificate(b,ends,start,pivot,selected,bad,local_ends=local)
    return ends0,start0,local0,ends,start,local,a,b,p0,p1,c0,c1


def check_pair(result, label):
    ends0,start0,local0,ends,start,local,a,b,p0,p1,c0,c1 = result
    eq(ends0,ends,label+" ends")
    eq(start0,start,label+" start")
    eq(local0,local,label+" local ends")
    live = torch.arange(a.shape[1],device=a.device)[None,:] < local[:,None]
    eq(a[live].contiguous().view(torch.int32),b[live].contiguous().view(torch.int32),
       label+" live FP32 bits")
    eq(p0,p1,label+" packed score bits and IDs")
    eq(c0,c1,label+" certificate counts")
    print(dict(check=label, start=int(start), live=local.tolist(), ok=True),flush=True)


def main():
    assert torch.cuda.get_device_capability() == (8,0)
    torch.manual_seed(2027)
    device = torch.device("cuda")
    cap,page,dim,heads,rows = 1048576,64,128,32,5
    # Small physical cache reused through a long permuted logical page table.
    # Deliberately keep packed page stride and strided logical table.
    pages = 257
    keys = torch.randn(pages,page,dim,device=device).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-4,1,(pages,page),device=device).float())
    payload = page*(dim+4)
    raw = torch.empty((pages,payload+64),device=device,dtype=torch.uint8)
    packed = raw[:,:payload]
    packed[:,:page*dim].copy_(keys.view(torch.uint8).reshape(pages,-1))
    packed[:,page*dim:].copy_(scales.view(torch.uint8).reshape(pages,-1))
    cache = packed.view(pages,page,1,dim+4)
    table = torch.randint(-1,pages+1,(1,2*(cap//page)),device=device,dtype=torch.int32)[:,::2]
    q = torch.randn(1,rows,heads,dim,device=device).to(torch.float8_e4m3fn)
    w = torch.rand(rows,heads,device=device,dtype=torch.float32)
    lens = torch.tensor([32768],device=device,dtype=torch.int32)
    # Native 1D, native 2D, flat with strided 2D lengths, and empty lengths.
    check_plan(lens,1,rows,cap,page,table)
    check_plan(torch.tensor([[0,1,2047,32768,cap]],device=device,dtype=torch.int32),
               1,rows,cap,page,table)
    check_plan(torch.arange(2*rows,device=device,dtype=torch.int32).reshape(rows,2)[:,::2],
               rows,1,cap,page,table)
    check_plan(torch.zeros(1,device=device,dtype=torch.int32),1,rows,cap,page,table)
    # Compare both physical-address paths, not just the plan.
    rank = WORLD-1
    args = (q,cache,w,lens,table,cap,None,rank)
    check_pair(run_pair(*args),"short_eager")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_pair(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        result = run_pair(*args)
    graph.replay()
    check_pair(result,"short_graph")
    lens.fill_(cap)
    table[:,::11].fill_(-1)
    graph.replay()
    check_pair(result,"long_graph_changed_pages")
    lens.fill_(0)
    graph.replay()
    check_pair(result,"empty_graph")
    lens.fill_(32768)
    graph.replay()
    check_pair(result,"restored_short_graph")
    # Also exercise explicit request indices in the flat decode layout.
    flat = q.reshape(rows,1,heads,dim)
    flat_lens = torch.arange(32768-rows+1,32769,device=device,dtype=torch.int32)[:,None]
    indices = torch.zeros(rows,device=device,dtype=torch.int32)
    indices[-1] = -1
    check_pair(run_pair(flat,cache,w,flat_lens,table,cap,indices,rank),"flat_invalid_request")
    print(dict(component_gate="PASS_OFFSET_PRIMITIVES",
               deployment_gate="PENDING_TP8_AND_FULL_MODEL"),flush=True)


if __name__ == "__main__":
    main()
