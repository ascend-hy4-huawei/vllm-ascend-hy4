#!/usr/bin/env bash
set -euo pipefail

vllm_source="${1:-/vllm-workspace/vllm}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
patch_file="${script_dir}/vllm.patch"

git -C "${vllm_source}" rev-parse --show-toplevel >/dev/null
if git -C "${vllm_source}" apply --reverse --check "${patch_file}" 2>/dev/null; then
    echo "HY4 vLLM patch is already applied."
elif git -C "${vllm_source}" apply --check "${patch_file}"; then
    git -C "${vllm_source}" apply "${patch_file}"
    echo "Applied HY4 vLLM patch."
else
    echo "HY4 patch conflicts with this vLLM checkout; see vllm-base.txt for the tested revision." >&2
    exit 1
fi
