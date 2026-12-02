#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Select the verified physical GPU before the training Python process starts.
pilot_gpu_csv="$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free --format=csv,noheader,nounits)"
pilot_gpu_uuid="$(awk -F', ' '$1=="1" && $3=="NVIDIA GeForce RTX 3090" {print $2}' <<< "$pilot_gpu_csv")"
if [[ -z "$pilot_gpu_uuid" && $(wc -l <<< "$pilot_gpu_csv") -eq 1 ]]; then
    pilot_gpu_uuid="$(awk -F', ' '$1=="0" && $3=="NVIDIA GeForce RTX 3090" {print $2}' <<< "$pilot_gpu_csv")"
fi
if [[ -z "$pilot_gpu_uuid" ]]; then
    echo "Requested RTX 3090 is not safely identifiable; refusing to launch." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$pilot_gpu_uuid"
.venv-continual/bin/python -u -m experiments.continual "${1:-all}"
if [[ "${1:-all}" == all || "${1:-all}" == summarize ]]; then
    .venv-continual/bin/python scripts/summarize_continual_curvature.py
    .venv-continual/bin/python scripts/plot_continual_full_history.py
    .venv-continual/bin/python scripts/verify_continual_pilot.py
fi
