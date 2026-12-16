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
    args = p.parse_args()
    for word, rgb in [("red", (255,0,0)), ("alpha", None), ("blue", (0,0,255)), ("beta", None)]:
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
        print(word, n, repr(answer[:80]))
        if n <= 4096 or answer.strip().lower().strip(".!") != word:
            raise SystemExit("Check chunk length or answer")


if __name__ == "__main__":
    main()
