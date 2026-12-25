#!/usr/bin/env bash
set -eu
root="${1:-$HOME/plex-7b}"
case "$root" in "~/"*) root="$HOME/${root:2}";; esac
cd -- "$root" || { echo "Plex checkout not found: $root" >&2; exit 2; }
test -x .venv-p7/bin/python || { echo "Missing .venv-p7 Python environment" >&2; exit 2; }
test -f scripts/PlexLocal.py && test -f scripts/plex_p7_worker.py || { echo "P7 dashboard files missing; update the approved branch" >&2; exit 2; }
export PLEX_P7_ROOT="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-p7/bin/python -c 'import torch, transformers, accelerate, bitsandbytes; from huggingface_hub import snapshot_download; assert torch.cuda.is_available(), "CUDA unavailable in WSL"; snapshot_download("Qwen/Qwen2.5-Coder-7B-Instruct", revision="c03e6d358207e414f1eca0bb1891e29f1db0e242", local_files_only=True)' || { echo "Plex preflight failed: check CUDA, dependencies and pinned local model cache" >&2; exit 3; }
exec .venv-p7/bin/python scripts/PlexLocal.py --p7
