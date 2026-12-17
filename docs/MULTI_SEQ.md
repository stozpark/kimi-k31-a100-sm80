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

## Concurrent guarded rows (experimental)

Replace --multi-seq-fallback with --multi-seq-prefill in the command above.
Keep --image-fast-prefill, --prefill-key-reuse and --image-route-stats.
Run the same 2, 4 and 8 client waves for each arm on an isolated pool.

1. Audit with --graph eager --prefill-shard shadow-rows. Inspect
   SM80_INDEXER_AUDIT for mode shadow-rows, chunk_requests > 1, PASS,
   exact live scores, valid selections, and no failed_checks. Separately
   exercise mixed_decode=true. A singleton chunk does not validate a
   multi-request chunk. Confirm reused_pairs > 0 for pair coverage.
2. Candidate uses --graph decode --prefill-shard guarded-rows. Confirm
   scheduled > 1 and handled > 0 in the same worker prefill record.
   Decode rows are never sent to the prefill scorer. A batch with both
   kinds uses only the prefill chunk's query and output slices.
3. Compare against --multi-seq-fallback at the same limit. Disable stats
   for timing. Restore the fallback flag if coverage or parity fails.

Fresh text and image requests are tracked by ID across scheduler reordering.
Unknown, resumed or unsupported participants cause stock fallback for that
step. Request-local keys use the existing half-open row bounds. Adjacent
queries share key tiles only for equal starts. Any rejected row triggers
full-window native repair. Small or incompatible chunks may bypass sharding.
Host verification: TRITON_INTERPRET=1 python tests/offline_multi_seq.py

## Concurrent image prefix caching and benchmark

On a fresh isolated server use the launch example above with --seqs 8.
For the reference use --multi-seq-fallback without --prefix. Restart with
--multi-seq-prefill instead, first without --prefix and then with --prefix.
Keep image-fast and key reuse. Prefix reuse is native vLLM. A new request
with computed tokens causes stock scoring for the participating step,
including other requests in that step. Cold eligible batches can still shard.
Prefix caching is excluded from the multi-seq-fallback control.

Run one command per server in order, with VLLM_API_KEY set and unique files.
Use fresh caches, especially when replaying an identical reference nonce.

    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --out control.json
    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --reference control.json --out fast.json
    python scripts/bench_multi_seq.py --base http://127.0.0.1:8421/v1 --reference fast.json --prefix --out cached.json

Each run uses 3 rounds at each client count 1,2,4,8 with cold prompts,
reverse-order repeats, changed images with unchanged text clients, and
repeats of that wave. Labels precede the image. Long hits (>=4096 tokens)
must follow the repeat pattern. A wrong answer fails. STRICT_IDS_INCONCLUSIVE
returns nonzero but retains a semantically correct report for comparison.
Inspect repeat_id_differences and id_differences separately. Client concurrency
does not establish scheduler occupancy or GPU parity. Check worker logs too.

Ratios are candidate/reference per matching wave. TTFT starts at request send
and ends at the first streamed token ID, including reasoning. TPOT uses first
to last token event divided by output length minus one. Single-event answers
have no TPOT. total_tok_s includes prefill and uses the whole wave wall time.
Short answers and speculative bursts limit timing precision. These are
client observations, not isolated kernel timings. The probe requires streamed
token IDs and final usage. Missing telemetry fails the probe.
