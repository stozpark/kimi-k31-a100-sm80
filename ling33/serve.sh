#!/usr/bin/env bash
set -euo pipefail
model=${1:?usage: bash serve.sh MODEL_PATH}
shift
export VLLM_USE_DEEP_GEMM=0
# Four dense layers precede 68 routed layers. Avoid inheriting Kimi PP4 splits.
export VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-38,34}
case "$VLLM_PP_LAYER_PARTITION" in
    38,34|36,36) ;;
    *) echo "Ling TP8 PP2 expects 38,34 or 36,36. Check VLLM_PP_LAYER_PARTITION." >&2; exit 2 ;;
esac
case "${LING_PROFILE:-smoke}" in
    smoke) budget=2048; context=8192; prefix=0 ;;
    reuse) budget=8192; context=32768; prefix=1 ;;
    *) echo 'LING_PROFILE must be smoke or reuse' >&2; exit 2 ;;
esac
budget=${LING_BATCHED_TOKENS:-$budget}
context=${LING_MAX_LEN:-$context}
prefix=${LING_PREFIX:-$prefix}
[[ $budget =~ ^[1-9][0-9]*$ && $context =~ ^[1-9][0-9]*$ ]] || exit 2
opts=()
case "$prefix" in
    0) opts+=(--no-enable-prefix-caching) ;;
    1) opts+=(--enable-prefix-caching) ;;
    *) exit 2 ;;
esac
case "${LING_CUSTOM_AR:-0}" in
    0) opts+=(--disable-custom-all-reduce) ;;
    1) ;; # Allow vLLM's topology checks to decide.
    *) exit 2 ;;
esac
mode=${LING_CSA_SM80:-off}
case "$mode" in
    off|on|shadow) ;;
    *) echo "LING_CSA_SM80 must be off, shadow or on" >&2; exit 2 ;;
esac
extra=$(printf '{"kda_prefill_backend":"triton","kda_decode_backend":"triton","ling_sm80_prefill":"%s"}' "$mode")
echo "Ling SM80 CSA prefill requested=$mode" >&2
echo "context=$context budget=$budget prefix=$prefix custom_ar_allowed=${LING_CUSTOM_AR:-0}" >&2
echo "Ling SM80 TP8 PP2 partition=$VLLM_PP_LAYER_PARTITION" >&2
exec vllm serve "$model" --trust-remote-code --served-model-name ling33 \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --distributed-executor-backend ray --enable-expert-parallel \
    --additional-config "$extra" \
    --linear-backend marlin --moe-backend marlin --dtype bfloat16 --kv-cache-dtype auto \
    --gpu-memory-utilization 0.85 --max-model-len "$context" \
    --max-num-seqs 1 --max-num-batched-tokens "$budget" --enable-chunked-prefill \
    --enforce-eager "${opts[@]}" --port "${LING_PORT:-8200}" "$@"
