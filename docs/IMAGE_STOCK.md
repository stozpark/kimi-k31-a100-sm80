# Experimental C1 image serving on c902dca

Apply this branch's overlay to the pinned vLLM sources on every rank. Do not mix workers. Keep the existing vision server available for rollback. No CUDA changes.

Use scripts/launch.py with the existing four-node spec4 Marlin flags and model/draft paths. Remove --text-only and --prefix. Add:

    --seqs 1 --batch-tokens 4096 --graph decode --prefill-shard guarded-rows --prefill-key-reuse --image-stock-prefill

Vision stays enabled. Only a fresh text request with explicit empty mm_features and token IDs can use row sharding. Cached chunks inherit eligibility by request ID. Unknown, resumed with computed tokens on admission, embedding and image inputs default to stock prefill. Decode is unchanged. Use identical settings on all ranks.

On an isolated endpoint with VLLM_API_KEY set:

    python scripts/smoke_image_stock.py --base http://127.0.0.1:8341/v1 --model MODEL_ALIAS

Compare with vision enabled and the three prefill flags omitted. Check >4096 token prompts and alternating red/text/blue/text answers. This checks behavior only. Confirm actual run_window dispatch separately with instrumentation on eligible long text, zero invocations for image prompts. Check vision memory, 128K/256K/979K text TTFT, needle answers and decode TPOT before rollout.

## Separate text experiments

Restore --text-only and remove --image-stock-prefill. Keep guarded-rows and key reuse.
For per-layer component sampling use --graph eager --pp-layer-profile decode01 --pp-profile-phase decode --decode-components. Indexer is nested in attention. Missing timings are unknown. Eager timings are diagnostic only.

For graph decode compare --tp-indexer-shard off, rows-guarded and context-merge-balanced-offset separately. First check guarded candidates in eager with --tp-indexer-audit. Use matched prompts, actual token counts, warmups and repeated trials. Record ITL, TPOT, accepted draft tokens and fallback counts. No GPU qualification yet.
