# Image stock C1, TP8 × PP4

Use the restricted launcher on each node. Dry-run first, then add --run.
Set VLLM_API_KEY in the service environment. The default bind is loopback.

    python scripts/serve_stable.py --model MODEL --draft DRAFT --head HEAD --rank 0 --iface IFACE

Use ranks 0 through 3. This profile retains stock image prefill, guarded text
rows with key reuse, decode graphs and fixed DSpark 4. It clears inherited
KIMI_SM80_* overrides. The general launch.py is for experiments and does not
enforce this allowlist. No automatic rollout or GPU qualification is implied.

Keep image-fast, prefix, paged owners and adaptive verification out until
their respective GPU gates pass. Do not tune small-M tiles, warp counts,
context merge, direct select, local pair, score streaming or sorted top-k in
this profile. Their measurements did not establish a win over the baseline.
