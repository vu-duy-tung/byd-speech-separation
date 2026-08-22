#!/bin/bash
# RecorrNet-v2 Aishell1Mix FT from English WSJ (same init as SR-CorrNet).
# Same clean+both ratio / N-weights as 1ch_aishell1mix_var_2_5spk_clean_both.
set -euo pipefail
cd /data/mino/BYD/SR_CorrNet_SS
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
export NCCL_CUMEM_ENABLE=0
export TORCH_NCCL_ENABLE_MONITORING=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
exec python run.py \
    --model SR_CorrNet_SS \
    --engine_mode train \
    --config 1ch_aishell1mix_var_2_5spk_recorr_v2.yaml \
    --gpuid "${GPUID:-0,1,2,3,4}"
