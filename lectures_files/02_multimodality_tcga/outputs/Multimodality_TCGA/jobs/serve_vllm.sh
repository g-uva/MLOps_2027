#!/usr/bin/env bash
set -euo pipefail
: "${CONTAINER_PATH:?Set CONTAINER_PATH to your vLLM Apptainer image}"
apptainer exec --nv -B "$PWD" "$CONTAINER_PATH" vllm serve "Qwen/Qwen3-4B-AWQ"   --port "${PORT:-8000}" --max-num-seqs 32 --max-model-len 4096 --gpu-memory-utilization 0.9
