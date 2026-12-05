#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
src="${1:?Usage: build_sm80.sh /path/to/patched-vllm-source [local-image-tag]}"
tag="${2:-kimi-k31-sm80:cu13}"
test "$(git -C "$src" rev-parse HEAD)" = a6e87997b5ae45214ec82fc8809ea1ed859579a3
python3 "$root/scripts/verify_runtime.py" --source "$src"
# Pinned upstream Dockerfile uses CUDA 13.2.1 and its matching PyTorch builder.
# Do not override CUDA_VERSION alone: the compiler and PyTorch must match.
docker build -f "$src/docker/Dockerfile" --target vllm-openai \
  --build-arg torch_cuda_arch_list=8.0 \
  --build-arg "max_jobs=${MAX_JOBS:-16}" \
  -t "$tag" "$src"
docker run --rm --entrypoint python -v "$root:/port:ro" "$tag" \
  /port/scripts/verify_runtime.py
docker run --rm --entrypoint python "$tag" -c \
  'import torch,vllm; assert (torch.version.cuda or "").startswith("13."); print(torch.__version__,torch.version.cuda,vllm.__version__)'
docker image inspect "$tag" --format '{{.Id}}' | tee "$root/image.lock"
echo "Local image ID, not registry digest. Export/import the same image or SIF on all nodes; verify GPU and overlay before serving."
