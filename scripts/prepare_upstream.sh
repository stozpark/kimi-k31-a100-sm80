#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${1:-vllm-src}"
commit=a6e87997b5ae45214ec82fc8809ea1ed859579a3
if [[ -e "$dest" ]]; then
  echo "Destination must not exist: $dest" >&2
  exit 1
fi
git init "$dest"
git -C "$dest" remote add origin https://github.com/vllm-project/vllm.git
git -C "$dest" fetch --depth 1 origin "$commit"
git -C "$dest" checkout --detach FETCH_HEAD
python3 "$root/scripts/apply_overlay.py" "$dest" --apply
git -C "$dest" status --short
