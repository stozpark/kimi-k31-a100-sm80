"""Exercise serve.sh with stub vllm, including invalid options."""

import itertools
import os
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

with TemporaryDirectory() as d:
    exe = Path(d) / "vllm"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    exe.chmod(0o755)
    count = rejected = 0
    for graph, ar, decode, prefill in itertools.product(
        ["eager", "decode", "bad"],
        ["0", "1", "tp8", "bad"],
        ["off", "shadow", "on", "bad"],
        ["off", "on", "shadow"],
    ):
        env = dict(
            PATH=d + ":" + os.environ["PATH"],
            LING_GRAPH=graph,
            LING_CUSTOM_AR=ar,
            LING_CSA_DECODE=decode,
            LING_CSA_SM80=prefill,
        )
        r = subprocess.run(
            ["bash", str(Path(__file__).with_name("serve.sh")), "/model"],
            env=env,
            text=True,
            capture_output=True,
        )
        if "bad" in (graph, ar, decode) or (
            graph == "decode" and "shadow" in (decode, prefill)
        ):
            assert r.returncode == 2 and not r.stdout
            rejected += 1
            continue
        assert r.returncode == 0, r.stderr
        argv = r.stdout.splitlines()

        def arg(k):
            return argv[argv.index(k) + 1]

        assert ("--enforce-eager" in argv) == (graph == "eager")
        assert ("--compilation-config" in argv) == (graph == "decode")
        if graph == "decode":
            assert json.loads(arg("--compilation-config")) == dict(
                cudagraph_mode="FULL_DECODE_ONLY",
                decode_cudagraph_capture_request_sizes=[1],
            )
        assert ("--disable-custom-all-reduce" in argv) == (ar == "0")
        assert (
            arg("--tensor-parallel-size") == "8"
            and arg("--pipeline-parallel-size") == "2"
        )
        assert arg("--max-num-seqs") == "1"
        cfg = json.loads(arg("--additional-config"))
        assert cfg["ling_sm80_decode"] == decode and cfg["ling_sm80_prefill"] == prefill
        assert cfg["ling_tp8_ar"] == (ar == "tp8")
        count += 1
    print("PASS decode launch", count, "allowed", rejected, "rejected")
