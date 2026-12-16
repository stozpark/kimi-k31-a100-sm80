# Diagnose SM80 prefill Top-K ordering

Use a dedicated idle C1 text server with the patched overlay on every node.
Keep the production port and environment separate. This diagnostic changes
**prefill only**. Decode graph replay, scoring formulas, selection and tie
breaking are unchanged. Valid IDs are ordered by ascending logical position
after native selection and repair. Negative padding stays in place, including
internal holes. Duplicates are preserved.

## One model load first

Use the same scripts/launch.py arguments on each node as the known spec4
Marlin QDQ configuration, with its normal per-node rank. Keep TP8 PP4,
--pp-layers 24,23,23,23, --seqs 1, --text-only, --graph decode,
--prefill-shard guarded-rows, --prefill-key-reuse, --spec 4 and the
existing draft options. Omit --prefix. Choose a free API and master port.
Add --topk-probe /shared/private/p7-run1 to **every** node. Use a fresh
writable directory with coherent atomic renames shared by all workers and
the client. No concurrent clients. Workers must see the same files.

Save the original fully templated P7 prompt as a flat JSON array of token IDs.
Do not include generated tokens. The client does not retokenize or add BOS.
Use a prompt that actually reaches sparse prefill and a guarded window
(width >=4096, rows >=8). A short prompt may use dense attention only.
Use the shortest known reproducer, not a synthetic million-token sweep.

```bash
probe() {
  python scripts/topk_probe.py --root /shared/private/p7-run1 \
    --url http://127.0.0.1:8422/v1/completions --model kimi-k31 \
    --ids p7_ids.json --position 15 "$@"
}
probe
```

The client uses VLLM_API_KEY if set. It counts generated tokens from 1,
including reasoning tokens. It requests top-5 logprobs with token IDs
and compares only through the first split. The relative gap is the difference
of the same two logprobs (first run's leading pair). Missing pair means no
gap estimate. Raw JSONL is saved after every successful trial with a prompt
digest, output IDs, scores and worker samples. Protect these files as model
output. A failed request or missing worker receipt invalidates that trial.
If the client dies mid-request, drain it before starting a new experiment
and use a fresh directory on restart.

| Arm | Prefill route | Key reuse | Sort | Spec |
|---|---|---|---|---|
| A | stock | off | off | 4 |
| B | guarded-rows | off | off | 4 |
| C | guarded-rows | on | off | 4 |
| D | stock | off | on | 4 |
| E | guarded-rows | on | on | 4 |
| F | guarded-rows | on | on | 0 |

C runs twice, then once more if necessary. Stop if no token split or gap
range >=0.02 nat occurs. This is a screening threshold (--gap-trigger),
not a statistical test. Otherwise try E twice, adding a third E only if
it appears stable. The default spends 3 to 6 requests. A/B/D are optional.

* C varies and E stabilizes. Check sampled_order_only > 0 and E
  sampled_published_diff_same_set = 0. Confirm with **probe --arms CE**
  (interleaved) to reduce time drift, or **probe --arms AD** to test stock.
* Both vary. Check **probe --arms AD**. If A is stable and C is not,
  **probe --arms B** compares against existing A and C without reloading.
  A versus B isolates sharding, B versus C isolates reuse. Use **probe
  --arms ABCDE --repeats 2** only for a full panel.
* If E still varies, optionally load F separately with --spec 0 and remove
  spec-only flags (draft, fused Markov, fused KDA verify, draft options).
  Keep the same guarded-rows, key reuse, graph mode and prompt. Use a fresh
  shared directory on server and client, then run **probe --arms F** with
  that root. Spec off changes execution shapes too. It cannot by itself
  prove a rejection bug.

Each receipt samples one row per rank in the first qualifying chunk, not
every layer. Counts are ranks, not independent observations. A differing
multiset may reflect an upstream difference or a cutoff tie. Even stable
samples cannot exclude differences elsewhere. Combined CE or AD output
measures cross-arm differences, not within-arm variance. Sorting can change
the greedy answer while stabilizing it. Decode Top-K, routing and other
sources remain possible. A/D use stock scoring within a shard-capable
server with shared workspace reservation. They are not a stock installation.

The diagnostic performs TP control broadcasts, sample copies and file I/O.
Do not benchmark throughput with it. For a later timing run use the
standalone --sort-prefill-topk flag instead of --topk-probe. Without either
flag the prefill IDs are left untouched. For a fixed-prefix supplementary
test append the common 14 output IDs to the original prompt and request
--position 1. This moves those tokens into prefill, changing the original
decode conditions.

CPU checks from the repository root

```bash
PYTHONPATH=.:overlay python -m unittest discover -s tests -p test_topk_probe.py
```
