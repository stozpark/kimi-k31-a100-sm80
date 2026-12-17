"""Restricted C1 image-stock profile. Only deployment parameters are configurable."""
import argparse
import os
from pathlib import Path
import sys

PROFILE = """--layout 4n-tp8-pp4 --pp-layers 24,23,23,23 --context 1048576
--seqs 1 --batch-tokens 4096 --mem 0.96 --graph decode --spec 4
--experimental-spec-pp --pack-dsa --fused-markov --marlin-situ-qdq
--image-stock-prefill --prefill-shard guarded-rows --prefill-key-reuse""".split()


def arguments(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("model", "draft", "rank", "head", "iface"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--master-port", type=int, default=29501)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--run", action="store_true")
    args = vars(p.parse_args(argv))
    run = args.pop("run")
    return PROFILE + ["--"+k.replace("_","-")+"="+str(v) for k,v in args.items()] + (["--run"] if run else [])


if __name__ == "__main__":
    flags = arguments(sys.argv[1:])
    env = {k:v for k,v in os.environ.items() if not k.startswith("KIMI_SM80_")}
    os.execve(sys.executable, [sys.executable, str(Path(__file__).with_name("launch.py")), *flags], env)
