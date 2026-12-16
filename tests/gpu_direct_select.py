"""Check the context merge final selection in isolation on CPU or CUDA."""
import argparse


def check(device):
    import torch
    graph_mode = device == "cuda"
    for rows in range(1, 9):
        selected = torch.arange(rows * 2048, dtype=torch.int32, device=device).reshape(rows, -1)
        fallback = -selected - 1
        flag = torch.zeros((), dtype=torch.bool, device=device)
        storage = torch.full((rows+1, 2048), -7, dtype=torch.int32, device=device)
        out = storage[:rows]
        def direct():
            torch.where(flag, fallback, selected, out=out)
        direct()
        if graph_mode:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                direct()
        for reject in (True, False, True, False):
            flag.fill_(reject)
            selected.add_(1)
            fallback.sub_(1)
            out.fill_(-9)
            if graph_mode:
                graph.replay()
            else:
                direct()
            expected = torch.where(flag, fallback, selected)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            assert storage[-1].eq(-7).all().item()
    print(device, "32 exact selections passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    check(parser.parse_args().device)
