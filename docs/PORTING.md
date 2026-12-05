# Porting gates and performance priorities

## P0: exact upstream
Record the official image digest and actual upstream revision from image provenance. Do not substitute unrelated vLLM versions. Inventory Kimi model dispatch, DSA packed caches, KDA recurrent state, latent-expert MoE and DSpark. The connected upstream GitHub directory listing did not expose K3.1 implementation paths during this session; the published day-0 documentation does. This discrepancy prevents a source-pinned, reviewed production patch. Use the official image itself or the matching source checkout as authoritative. CUDA 13 only, target SM80; verify actual kernel launch, ABI, and runtime.

## P1: correctness
| Component | Required tests |
|---|---|
| MXFP4 | scale/unpack, latent projections, SiTU, shared expert, routing and TP/EP reduction |
| DSA | ragged/paged cache, causal masking, top-k, tied scores, short and long context |
| Sparse MLA | Kimi-specific packed KV layout, output gate, NoPE, qk shapes; FP32 reference |
| KDA | recurrent/conv state, prefill/decode, cache isolation, speculative rollback |
| PP/TP | stage placement, per-GPU peak memory, aux hidden-state transfer, greedy parity |
| DSpark | probability/rejection, acceptance length, rollback, tool calls |

Small tensors first, then checkpoint layers, then full model. Preserve target MXFP4 and report any activation/cache precision changes. Long-context passkey/retrieval, deterministic and sampled coding prompts, no NaNs or cache contamination. No performance qualification without correctness.

## P2: latency
1. Profile steady-state decode using Nsight Systems and Compute; separate prefill, draft, verification, collectives and idle gaps.
2. Fuse MXFP4 scale application and expert compute without materializing full BF16 weights per token. Marlin W4A16 only after proving compatibility with exact latent/SiTU format.
3. Tiled paged indexer; exact top-2048 and Kimi-specific sparse MLA; no full-cache dequantization each step. BF16 Tensor Cores, FP32 softmax accumulation. KDA recurrence/norm/gate fusion after parity.
4. Decode CUDA graph after eager parity; remove CPU sync. Tune graph shapes to C1, speculative token count and recurrent state.
5. Compare TP8/PP3, TP8/PP4, TP16/PP2. Gate TP24/32 and verify shape divisibility. Balance stage time, not merely layer count. Measure small-message all-reduce latency, not advertised network throughput.
6. DSpark draft 3/4/5/7. Verify PP auxiliary state and rollback. Acceptance length / full draft+verify+communication time determines speed. A mean of 4 output tokens per step requires <=40ms/step for 100 tok/s.
7. DCP and EP only if supported; compare C1 vs C4/8/16 separately. Blackwell NVLink mailbox/CuTe kernels cannot be assumed portable.

## Status
Initial harness only. No reviewed Kimi-specific SM80 patch, no GPU kernel compilation, no service or accuracy benchmark. New repository now exists; branch preserves main. Host tests are independent of target runtime. See README for reproducibility and private reporting.
