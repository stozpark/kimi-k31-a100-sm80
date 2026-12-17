# Experimental concurrent image service

Use scripts/launch.py on a separate TP8 PP4 test pool. Keep the same flags
on every rank. Set the local paths, head and interface and change RANK per node.

    python scripts/launch.py --layout 4n-tp8-pp4 --rank "$RANK" --head "$HEAD" \
      --iface "$IFACE" --model "$MODEL" --draft "$DRAFT" --port 8421 \
      --pp-layers 24,23,23,23 --context 1048576 --batch-tokens 4096 --mem 0.96 \
      --graph decode --spec 4 --experimental-spec-pp --pack-dsa --fused-markov \
      --marlin-situ-qdq --prefill-shard guarded-rows --prefill-key-reuse \
      --image-fast-prefill --image-route-stats --multi-seq-fallback --seqs 8

Dry run first. Set VLLM_API_KEY and append --run for the test service.
Start with --seqs 2, repeat at 4 and 8. Use the same limit for the client.

    python scripts/smoke_multi_seq.py --base http://127.0.0.1:8421/v1 --seqs 8

The limit is scheduler capacity. It does not reserve eight million tokens.
A mixed step invalidates singleton acceleration for its participants. A
later fresh singleton can qualify again. Stock prefill still uses the same
configured decode stack. No prefix cache, paged owners, or decode sharding.
Use --image-stock-prefill instead of --image-fast-prefill for a control
with stock image prefill and eligible singleton text acceleration.

Check actual scheduled counts in SM80 concurrent logs. Client overlap alone
does not prove batching. Verify route=image and handled > 0 on the isolated
requests, then repeat with stats off for timing. Compare startup KV capacity,
C1 TPOT, long TTFT, per-client latency, total output tokens/s and acceptance
against the previous C1 profile. Verify mixed responses and model quality.
No multi-request GPU qualification yet. Roll back with --seqs 1 and remove
--multi-seq-fallback.
