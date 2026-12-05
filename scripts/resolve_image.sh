#!/usr/bin/env bash
set -euo pipefail
image=${1:-vllm/vllm-openai:kimi-k31}
docker pull "$image" >&2
digest=$(docker image inspect "$image" --format '{{index .RepoDigests 0}}')
[[ "$digest" =~ @sha256:[a-f0-9]{64}$ ]] || { echo 'Missing immutable image digest' >&2; exit 1; }
docker run --rm --entrypoint python "$digest" -c 'import torch,vllm; print(torch.__version__,torch.version.cuda,vllm.__version__); assert (torch.version.cuda or "").startswith("13.")' >&2
printf '%s\n' "$digest"
