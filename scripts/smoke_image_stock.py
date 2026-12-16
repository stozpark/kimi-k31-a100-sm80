"""Alternating multimodal/text smoke test. No third-party dependencies."""
import argparse
import base64
import json
import os
import struct
import urllib.request
import zlib


def image(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb)*64)*64)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="OpenAI base URL ending in /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--check-prefix", action="store_true")
    args = p.parse_args()
    previous = None
    cases = [("red", (255,0,0)), ("alpha", None), ("blue", (0,0,255)), ("beta", None)]
    if args.check_prefix:
        cases = [cases[i] for i in (0,0,2,2,0,1,1,3)]
    for word, rgb in cases:
        content = []
        if rgb:
            content.append(dict(type="image_url", image_url=dict(url=image(rgb))))
        prompt = "Name the image color in one English word." if rgb else "Reply only with "+word
        content.append(dict(type="text", text="Ignore this padding: "+" x"*5000+"\n"+prompt))
        data = dict(model=args.model, messages=[dict(role="user", content=content)],
                    temperature=0, max_tokens=512)
        req = urllib.request.Request(args.base.rstrip("/")+"/chat/completions",
            data=json.dumps(data).encode(), headers={"Content-Type":"application/json",
                "Authorization":"Bearer "+os.environ["VLLM_API_KEY"]})
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.load(response)
        answer = result["choices"][0]["message"]["content"] or ""
        n = result["usage"]["prompt_tokens"]
        cached = (result["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
        print(word, n, repr(answer[:80]), "cached", cached)
        if args.check_prefix and word == previous and (cached is None or cached <= 0):
            raise SystemExit("No reported prefix hit; check server usage details and cache")
        previous = word
        if n <= 4096 or answer.strip().lower().strip(".!") != word:
            raise SystemExit("Check chunk length or answer")


if __name__ == "__main__":
    main()
