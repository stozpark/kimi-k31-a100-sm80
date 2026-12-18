"""Forced decode-prefix layout for CPU and TP8 component probes."""
import torch


def exercise(count, decode, width, device, evaluate):
    # Odd request boundaries exercise adjacent queries from different requests.
    rows = count * 9
    # Each TP replica must score identical inputs regardless of prior RNG use.
    rng = torch.Generator(device=device).manual_seed(2027)
    q = torch.randn(decode + rows + 1, 32, 128, device=device, generator=rng).to(torch.float8_e4m3fn)
    w = torch.rand(len(q), 32, device=device, generator=rng)
    keys = torch.randn(count * width, 128, device=device, generator=rng).to(torch.float8_e4m3fn)
    scales = torch.rand(len(keys), device=device, generator=rng)
    ix = torch.arange(rows, device=device, dtype=torch.int32)
    starts = (ix // 9) * width
    ends = starts + width - 8 + ix % 9
    out = torch.full((len(q), 2048), -777, device=device, dtype=torch.int32)
    region = slice(decode, decode + rows)
    out[region].fill_(-1)
    evaluate(q[region], (keys, scales), w[region], starts, ends, out[region])
    if not (bool((out[:decode] == -777).all()) and bool((out[-1] == -777).all())
            and bool((out[region] >= 0).all()) and bool((out[region] < (ends-starts)[:,None]).all())):
        raise AssertionError("modified decode/tail or missing/out-of-range selection")
