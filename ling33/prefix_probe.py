"""Compare a fresh APC-off baseline against APC-on using the same tokenizer IDs."""

import argparse, json, os, re, time
from pathlib import Path
from urllib.request import Request, urlopen


def post(route, **opts):
    req = Request(
        url + route,
        json.dumps(dict(model="ling33", **opts)).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=900) as response:
        return json.load(response)


def hits():
    with urlopen(url + "metrics", timeout=30) as r:
        data = r.read().decode()
    values = re.findall(
        r"^vllm:prefix_cache_hits(?:_total)?(?:\{[^\n]*?\})?\s+([\d.eE+-]+)", data, re.M
    )
    if not values:
        raise RuntimeError("prefix cache hit metric unavailable")
    return sum(map(float, values))


def run(ids):
    start = time.monotonic()
    result = post(
        "v1/completions",
        prompt=ids,
        add_special_tokens=False,
        temperature=0,
        ignore_eos=True,
        max_tokens=32,
        return_token_ids=True,
    )
    answer = result["choices"][0].get("token_ids")
    if not answer or len(answer) != 32 or result["usage"]["prompt_tokens"] != len(ids):
        raise RuntimeError(
            "Expected exactly 32 generated token IDs and unchanged prompt length"
        )
    print(len(ids), "tokens, elapsed s", round(time.monotonic() - start, 3))
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["record", "compare"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{int(os.getenv('LING_PORT', '8200'))}/"
    if args.mode == "record":
        unit = post(
            "tokenize",
            prompt="The quick brown fox jumps over the lazy dog. ",
            add_special_tokens=False,
        )["tokens"]
        common = (unit * (4096 // len(unit) + 1))[:4096]
        cases = []
        for text in [" Repeat the first word.", " Repeat the last word."]:
            ids = (
                common
                + post("tokenize", prompt=text, add_special_tokens=False)["tokens"]
            )
            cases.append([ids, run(ids)])
        with args.file.open("x") as f:
            json.dump(cases, f)
    else:
        cases = json.loads(args.file.read_text())
        for i in (0, 1, 0):
            ids, ref = cases[i]
            before = hits()
            got = run(ids)
            delta = hits() - before
            print("case", i, "prefix hit counter delta", delta)
            if got != ref:
                raise RuntimeError(
                    f"case {i}: first greedy mismatch at token "
                    + str(next(j for j in range(32) if got[j] != ref[j]))
                )
            if i == 1 and delta <= 0:
                raise RuntimeError("No cache reuse observed on shared prefix")
        print("PASS shared-prefix hit and greedy ID comparison")
