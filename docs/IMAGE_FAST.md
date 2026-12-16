# Experimental image and text row sharding

Apply the Python overlay on all TP8 PP4 nodes. Keep spec4, Marlin, draft and model arguments. Remove --text-only, --prefix and --image-stock-prefill. C1 only. No change to image encoding, placeholder insertion or decode.

* Reference: --seqs 1 --batch-tokens 4096 --graph decode --image-stock-prefill --prefill-shard guarded-rows --prefill-key-reuse
* Audit: --seqs 1 --batch-tokens 4096 --graph eager --image-fast-prefill --prefill-shard shadow-rows --prefill-key-reuse --image-route-stats
* Candidate after audit: --seqs 1 --batch-tokens 4096 --graph decode --image-fast-prefill --prefill-shard guarded-rows --prefill-key-reuse --image-route-stats

Run scripts/smoke_image_stock.py --base http://127.0.0.1:8341/v1 --model MODEL_ALIAS with VLLM_API_KEY in the environment. Check serial image and text requests. Require route=image and positive handled counts during image requests on eligible workers, and shadow PASS records with owner score and selection checks. Missing evidence is inconclusive. Check an image after a long text prefix and multiple images as well. A short dense prompt can skip DSA. Handled includes repairs. Counts describe request type, not whether a particular window contains image tokens.

Optional separate experiment: append --prefill-paged-kv shadow to audit and --prefill-paged-kv guarded to candidate. Require paged_owner=true in passing audits and positive paged chunk counts. Disable stats for timings. Compare repeated matched image and text TTFT, decode TPOT, answer quality and KV capacity. Roll back by using the reference flags. No GPU qualification yet.
