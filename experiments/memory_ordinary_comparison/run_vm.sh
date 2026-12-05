#!/usr/bin/env bash
# Run from a machine with the exact thesis Qwen weights and a working vLLM environment.
# No API credentials are needed or included in the transfer bundle.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
MODEL_PATH="${1:?Pass the local Qwen-3.6-27B model snapshot directory}"
shift
python experiments/memory_ordinary_comparison/generate.py --model "$MODEL_PATH" "$@"
