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
echo "Ling SM80 TP8 PP2 partition=$VLLM_PP_LAYER_PARTITION" >&2
exec vllm serve "$model" --trust-remote-code --served-model-name ling33 \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --distributed-executor-backend ray --enable-expert-parallel \
    --additional-config '{"kda_prefill_backend":"triton","kda_decode_backend":"triton"}' \
    --moe-backend marlin --dtype bfloat16 --kv-cache-dtype auto \
    --gpu-memory-utilization 0.85 --max-model-len 8192 \
    --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --enforce-eager --no-enable-prefix-caching --port "${LING_PORT:-8200}" "$@"
