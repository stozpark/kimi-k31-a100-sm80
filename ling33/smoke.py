"""Run against a local vLLM server loaded with the real checkpoint."""

import json
import os
from urllib.request import Request, urlopen


def post(route, **kwargs):
    body = json.dumps(dict(model="ling33", **kwargs)).encode()
    req = Request(
        f"http://127.0.0.1:{int(os.getenv('LING_PORT', '8200'))}/" + route,
        body,
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=900) as res:
        return json.load(res)


unit = post(
    "tokenize",
    prompt="The quick brown fox jumps over the lazy dog. ",
    add_special_tokens=False,
)["tokens"]
assert unit
for n in [512, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4097, 8160]:
    ids = (unit * (n // len(unit) + 1))[:n]
    r = post(
        "v1/completions",
        prompt=ids,
        temperature=0,
        max_tokens=16,
        ignore_eos=True,
        add_special_tokens=False,
    )
    assert r["usage"]["prompt_tokens"] == n and r["usage"]["completion_tokens"] == 16, r
    assert r["choices"][0]["finish_reason"] == "length", r
    print(n, repr(r["choices"][0]["text"]), flush=True)
