"""Check the actual argv emitted by serve.sh without starting the server."""

from pathlib import Path
import json
import itertools, os, subprocess, tempfile

with tempfile.TemporaryDirectory() as d:
    wrapper = Path(d) / "vllm"
    wrapper.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    wrapper.chmod(0o755)
    for profile, budget, prefix, ar, mode in itertools.product(
        ["smoke", "reuse"],
        ["", "2048", "4096", "8192", "16384"],
        ["", "0", "1"],
        ["0", "1"],
        ["off", "on", "shadow"],
    ):
        env = dict(
            PATH=d + ":" + os.environ["PATH"],
            LING_PROFILE=profile,
            LING_BATCHED_TOKENS=budget,
            LING_PREFIX=prefix,
            LING_CUSTOM_AR=ar,
            LING_CSA_SM80=mode,
        )
        result = subprocess.run(
            ["bash", str(Path(__file__).with_name("serve.sh")), "/model path"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        args = result.stdout.splitlines()
        assert args[:2] == ["serve", "/model path"]

        def arg(n):
            return args[args.index(n) + 1]

        assert arg("--max-num-batched-tokens") == (
            budget or ("2048" if profile == "smoke" else "8192")
        )
        on = prefix == "1" or (prefix == "" and profile == "reuse")
        assert ("--enable-prefix-caching" in args) == on and (
            "--no-enable-prefix-caching" in args
        ) != on
        assert ("--disable-custom-all-reduce" in args) == (ar == "0")
        assert arg("--linear-backend") == arg("--moe-backend") == "marlin"
        extra = json.loads(arg("--additional-config"))
        assert extra["ling_sm80_prefill"] == mode
        assert extra["kda_prefill_backend"] == extra["kda_decode_backend"] == "triton"
print("PASS launcher 180 argv combinations")
