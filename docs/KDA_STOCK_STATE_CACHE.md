# SM80 stock recurrent KDA state cache hints

Status: SOURCE_IMPLEMENTED / CPU_POLICY_PASS / GPU_UNQUALIFIED / DEFAULT_OFF.
Base 42f1651e88b882318794b3afc4a10734233a942c.

## Why not drop speculative state stores?

The stock fused_recurrent_kda_fwd_kernel already loads its accepted
FP32 state once per V tile, holds it across the recurrence in registers,
and writes every valid candidate's FP32 state to its original slot.
On a later verification call initial_token = num_accepted_tokens-1
selects the accepted prefix. The acceptance is not known when the
kernel writes the candidates. Dropping all but the final state would
break this contract. No RecoverSSM, cache compression, reconstruction,
state-slot remapping, or change to gate or recurrence math is introduced.

Prior --kda-state-cache applies only to the two-stage experimental
--fused-kda-verify path; this candidate tests the actual stock recurrent
path independently, without requiring that previous fusion.

## Implementation

--kda-stock-state-cache stock (default) / stream-store / stream-rw.
Only changes tl.load(p_state) and tl.store(p_final_state) cache
modifiers: ("",""), ("",".cs"), or (".cg",".cs").
Preserve all addresses, masks, dtype, FP32 register updates, K/V
tiling, reduction order, launch stages and every candidate state.
Source restoration (remove the two constexpr arguments and modifiers)
matches the entire original recurrent kernel exactly; packed decode
kernel unchanged. Actual CUDA lowering and bitwise parity unqualified.
No fewer logical state bytes or FLOPs; streaming hints may reduce
cache pollution, or may regress latency. At H=12,D=128, five candidate
tokens, a slot is 0.75 MiB and logical per-layer state traffic is
4.5 MiB (one load + five stores), not measured HBM traffic.

Eligible SM80 C1 Spec4, FP32 state, BF16 Q/K/V/output, D=128, raw
gate/beta fused stock recurrence, no batch invariant, no fusion plan
or two-stage KDA verify. Explicit component call rejects ineligible
mode; serving uses stock fallback for unsupported shapes. New launcher
flag isolated from integrated decode/prefill candidates; reset env
when off. Only eligible selected mode logs a selection message.

## Evidence and qualification

Local CPU policy tests 3/3 passed: 25 valid head/token shapes, 18
ineligible cases, valid/invalid mode and explicit/fallback contracts.
Executed helper blob fb2da0c738910327ff0eab2dd0b1780166f9a983;
test blob 3429ddc4ac95c811c6adba57d4356012e944dbe8.
These test the pure host policy, not the actual CUDA kernel or full
launcher. No A100 or model checkpoint accessed.

Fresh build and all-off comparison against unchanged venv5:
```sh
python scripts/host_check.py --torch-contracts
python tests/gpu_sm80_kda_stock_cache.py --heads 6 12 --layers 24
```
The GPU script covers all 25 length/accepted pairs and eight invalid,
empty, or repeated-slot cases, whole padded state and output bits,
int32/int64 indices, eager and persistent graph replay, and paired
cold-layer timing beyond nominal L2 capacity. Then compare separately
--kda-stock-state-cache stream-store and stream-rw on matched
spec4-marlin-qdq without --fused-kda-verify. Require real dispatch,
all-off parity, model logits/acceptance, 4K/32K/1M memory fit,
repeated paired TTFT/TPOT and no regression. No speed claim yet.
