"""Single-machine Gloo test of Ling PP control flow and EP ownership, synthetic layers."""

from datetime import timedelta
import os
import tempfile
import torch
import torch.distributed as gloo
import sys
import torch.multiprocessing as mp

import audit


class Shared:
    """Local transport for CPU sandboxes that cannot open Gloo sockets."""

    def __init__(self):
        ctx = mp.get_context("fork")
        self.sync = [ctx.Barrier(8, timeout=45) for _ in range(2)]
        self.all = ctx.Barrier(16, timeout=45)
        self.slots = torch.empty(2, 8, 512).share_memory_()
        self.pp = torch.empty(8, 2, 3, 4096).share_memory_()
        self.events = [ctx.Event() for _ in range(8)]
        self.index = 0

    def exchange(self, x, output):
        slots = self.slots[self.rank // 8, :, : x.numel()]
        slots[self.rank % 8].copy_(x.reshape(-1))
        barrier = self.sync[self.rank // 8]
        barrier.wait()
        if output is None:
            x.copy_(slots.sum(0).view_as(x))
        else:
            output.copy_(slots.reshape(8, 8, -1)[:, self.rank % 8].flatten())
        barrier.wait()

    def all_reduce(self, x, group):
        self.exchange(x, None)

    def all_to_all_single(self, out, x, group):
        self.exchange(x, out)

    def send(self, t, dst):
        self.pp[dst - 8, self.index].copy_(t)
        self.index ^= 1
        if self.index == 0:
            self.events[dst - 8].set()

    def recv(self, t, src):
        assert self.events[self.rank - 8].wait(45)
        t.copy_(self.pp[src, self.index])
        self.index ^= 1
        if self.index == 0:
            self.events[self.rank - 8].clear()

    def barrier(self):
        self.all.wait()


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    pp, tp = divmod(rank, 8)
    if isinstance(rendezvous, Shared):
        dist = rendezvous
        dist.rank = rank
        group = pp
    else:
        dist = gloo
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=16,
            timeout=timedelta(seconds=80),
        )
        group = [dist.new_group(list(range(start, start + 8))) for start in (0, 8)][pp]
    local, mapping, _ = audit.determine_expert_map(8, tp, 512)
    assert local == 64
    owner = (mapping >= 0).int()
    assert torch.equal(mapping[owner.bool()], torch.arange(64, dtype=torch.int32))
    dist.all_reduce(owner, group=group)
    assert owner.eq(1).all()
    # One routed vector per local expert sent to every peer, then returned.
    x = torch.arange(64, dtype=torch.float32) + rank * 1000
    got = torch.empty_like(x)
    dist.all_to_all_single(got, x, group=group)
    expected = torch.cat(
        [torch.arange(tp * 8, tp * 8 + 8) + (pp * 8 + j) * 1000 for j in range(8)]
    )
    assert torch.equal(got, expected.float())
    back = torch.empty_like(x)
    dist.all_to_all_single(back, got, group=group)
    assert torch.equal(back, x)
    audit.get_pp_group = lambda: type(
        "Stage", (), dict(is_first_rank=pp == 0, is_last_rank=pp == 1)
    )
    model = audit.BailingMoeV3Model()
    model.aux_hidden_state_layers = ()
    model._maybe_add_hidden_state = lambda *a: None
    model.norm = lambda h, r: (h + r, r)

    def make_layer(i):
        def apply(h, positions, r):
            partial = torch.tensor(tp + 1, dtype=torch.int32)
            dist.all_reduce(partial, group=group)
            assert partial.item() == 36
            return h + (i + 1) * partial, (
                torch.zeros_like(h) if r is None else r
            ) + positions[:, None] * (i + 1)

        return apply

    positions = torch.tensor([1, 2, 3])
    original = torch.arange(3 * 4096).reshape(3, 4096).float()
    for partition in (None, "38,34"):
        audit.envs.VLLM_PP_LAYER_PARTITION = partition
        lo, hi = audit.get_pp_indices(72, pp, 2)
        model.start_layer, model.end_layer = lo, hi
        model.layers = {i: make_layer(i) for i in range(lo, hi)}
        if pp == 0:
            out = model.forward(None, positions, inputs_embeds=original)
            assert set(out) == {"hidden_states", "residual"}
            dist.send(out["hidden_states"], rank + 8)
            dist.send(out["residual"], rank + 8)
        else:
            buf = {
                "hidden_states": torch.empty_like(original),
                "residual": torch.empty_like(original),
            }
            for t in buf.values():
                dist.recv(t, rank - 8)
            out = model.forward(None, positions, intermediate_tensors=buf)
            torch.testing.assert_close(
                out,
                original + (36 + positions[:, None]) * sum(range(1, 73)),
                rtol=0,
                atol=0,
            )
        dist.barrier()
        if rank == 0:
            print(
                "PASS 16",
                "Gloo" if dist is gloo else "shared-memory",
                "ranks, TP8 reductions, EP8 map/all-to-all, PP2 forward",
                partition or "36,36",
                flush=True,
            )
    if dist is gloo:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    audit.load()
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            worker,
            args=(Shared() if "--shared" in sys.argv else "file://" + d + "/store",),
            nprocs=16,
            start_method="fork",
        )
