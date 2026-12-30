#!/usr/bin/env bash
# Build a separate, pinned vLLM worktree. Never merge vLLM into the Kimi engine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=e48a6315fb225a65fdf0c48f84c0754207944c97
pr=f73692fde9bb864f73e839f28f4ffad90a561a02
dest=${1:?usage: bash prepare.sh NEW_DIRECTORY}
mkdir "$dest"
cd "$dest"
git init -q
git remote add origin https://github.com/vllm-project/vllm.git
git fetch --filter=blob:none --no-tags origin "$base" "$pr"
git merge-base --is-ancestor 14ba2347ad3eb3e4a50bf60959fbaf5058b68b85 "$base"
git checkout -qb ling33-sm80 "$base"
# Construct the expected resolved tree independently of Git's merge heuristics.
git apply --index "$here/68633.patch"
expected=$(git write-tree)
git restore --source=HEAD --staged --worktree -- .
conflict=vllm/models/deepseek_v32/common/kernels.py
if ! git merge --no-ff --no-commit "$pr"; then
    test "$(git rev-parse MERGE_HEAD)" = "$pr"
    test "$(git diff --name-only --diff-filter=U)" = "$conflict"
    git restore --source="$expected" --staged --worktree -- "$conflict"
fi
test "$(git write-tree)" = "$expected"
git diff --cached --check
git commit -qm "Merge vLLM #68633 preserving MXFP4 and FP8 indexer paths"
git apply --index "$here/ling.patch"
git diff --cached --check
git commit -qm "Use SM80 byte codecs in Ling CSA Hadamard and paged scoring"
git apply --index "$here/guards.patch"
git diff --cached --check
git commit -qm "Guard sparse MLA request rows and expose fused FP8 mapping"
git apply --index "$here/csa_sm80.patch"
git diff --cached --check
git commit -qm "Add opt-in SM80 key reuse and bounded Ling CSA top-k"
git apply --index "$here/decode.patch"
git diff --cached --check
git commit -qm "Enable opt-in SM80 decode selector and guarded TP8 priority"
git apply --index "$here/low_m.patch"
git diff --cached --check
git commit -qm "Tune packed KDA decode and port active-route alignment to Ling EP8"
git log --oneline -6
