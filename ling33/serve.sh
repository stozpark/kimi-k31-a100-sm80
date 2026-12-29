#!/usr/bin/env bash
set -euo pipefail
model=${1:?usage: bash serve.sh MODEL_PATH}
shift
export VLLM_USE_DEEP_GEMM=0
exec vllm serve "$model" --trust-remote-code --served-model-name ling33 \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --distributed-executor-backend ray --enable-expert-parallel \
    --moe-backend marlin --dtype bfloat16 --kv-cache-dtype auto \
    --gpu-memory-utilization 0.85 --max-model-len 8192 \
    --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --enforce-eager --no-enable-prefix-caching --port 8200 "$@"
