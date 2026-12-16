# SM80 experimental integration

Parent 1a9b367. Keep production unchanged. Apply the manifest to pinned upstream on all nodes. The added scheduler is a new Python module. No CUDA rebuild required for these diffs if the underlying build already matches.

1. Run PYTHONPATH=overlay python -m unittest discover -s tests. Preserve the previous image-fast configuration with prefix disabled as control. Run docs/IMAGE_FAST.md shadow checks before timing.
2. Add --prefix to --image-fast-prefill --prefill-shard guarded-rows --prefill-key-reuse --seqs 1. Native prefix caching handles hashing and KDA restoration. Positive computed-token admissions use stock residual prefill, including paged bypass. Run scripts/smoke_image_stock.py --base http://127.0.0.1:8341/v1 --model MODEL_ALIAS --check-prefix with VLLM_API_KEY and server usage details enabled. Repeat hits and correct changed-image answers are necessary but do not prove KDA equivalence. Compare warm vs cold next-token logits and state at 640-token boundaries using the actual runtime block size.
3. Separate synchronous experiment: --graph eager --draft-mode greedy-standard --spec 4 --experimental-spec-pp --adaptive-spec without --fused-markov or fused KDA verification. Native PP adaptive verification is unsupported. This scheduler keeps the draft width fixed and caps the next verification at two after three consecutive one-token updates. Three or more emitted tokens restore four. It uses only previous outputs. For sampling select --draft-mode probabilistic-standard. The greedy scheduler leaves nonzero temperature at full width. Neither scheduler accepts probabilistic-block. Run --graph eager first. --graph decode allows the normal full-width capture with stock dispatch fallback for unmatched shapes. A shortened step may execute eagerly. This does not implement variable-length PP graph capture. Compare first with the same synchronous fixed-length setup, then production graph decode. Verify actual scheduled counts and absence of fixed-width assumptions before use.
4. On independent runs compare --tp-indexer-shard rows-guarded and context-merge-balanced-offset with --decode-direct-select. Use --tp-indexer-audit in eager first. Compare candidate IDs, ties and fallback, then remove audit for timing.
5. With --marlin-situ-qdq --marlin-route-align compare --small-m-warps 4, 2 and 1. This tunes only Triton alignment for up to 64 routes. Confirm dispatch because prealigned inputs skip this kernel. Check route IDs, padding and outputs with repeated experts. Independently sweep --small-m-tile auto, 64x128, 128x64, 128x128 for both Marlin projections. These are K x N CTA choices from pinned ops.cu, one block per SM for forced shapes. Unsupported divisibility falls back per projection. Confirm kernel availability and compare FP32 reduction drift on hardware. No quantization change.
6. Start with each change isolated. For accepted combinations rerun text and alternating image prompts, cache misses/hits, long needles, 4K/32K TPOT, 128K/256K/979K TTFT, peak memory and KV capacity. Use identical hardware, prompt IDs and generation parameters, repeated warm trials and report medians and p95. Reject wrong answers, missing dispatch evidence or regressions. No GPU qualification or speed claims.

## CPU evidence and limitations

Run in an isolated host environment with CPU PyTorch, from repository root:

    PYTHONPATH=overlay OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
    PYTHONPATH=overlay python tests/gpu_direct_select.py --device cpu
    python scripts/kimi_a100_exact_math_checks.py
    python scripts/kimi_a100_address_state_checks.py

212 host tests passed in the retrieved test set (PyTorch 2.8.0 CPU). Direct select passed 32 CPU cases. The scheduler and paged orchestration tests use stand-ins for engine/GPU operations. The rational test checks standard rejection using min(p,q) plus residual mass at each history. An adaptive budget determined by earlier outputs preserves this local identity under the conditional draft law. The implementation still requires correct draft probability indexing and rollback in the deployed runner. Block-law checks are independent of this scheduler.

The address and state scripts model transcribed invariants. The optional checkpoint scan is informational, not a completeness gate. The known E8M0 code-zero discrepancy remains open. Upstream blob IDs for 42 modified files matched the manifest. No GPU, real weights, throughput, actual cache-hit parity or end-to-end equivalence certification.
