# Experimental paged TP8 row owners

Use identical patched workers. C1 text only, TP8 PP3/4. Keep the image serving configuration separate. No GPU qualification yet.

1. Reference: --seqs 1 --text-only --graph decode --prefill-shard guarded-rows --prefill-key-reuse
2. Audit on a short isolated run: --seqs 1 --text-only --graph eager --prefill-shard shadow-rows --prefill-paged-kv shadow --prefill-key-reuse
3. Require PASS with paged_owner=true and positive reused_pairs (eligible pairs). Check actual pair dispatch with a profiler. Inspect rejected rows, repair and score bits. Missing coverage is inconclusive. Shadow returns native indices.
4. Candidate: add --prefill-paged-kv guarded to step 1. Compare matched prompt lengths, TTFT, peak memory, decode TPOT and needle answers. Remove this flag to roll back.

The owner scores its own rows directly against the single page table. Native scratch is populated on first reference or repair. Unsupported chunks use the existing gathered path. Metadata checks synchronize with the host. Savings depend on repair frequency and page locality. No streaming score blocks or prefix-specific optimizations were added.
