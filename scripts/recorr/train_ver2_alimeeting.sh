#!/bin/bash
# RecorrNet-v2 continue: resume epoch 7 from this config's latest.pth.
# Full Aishell1Mix ver2 + 10% AliMeeting Train headset. GPUs default 1-5.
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
    --config 1ch_aishell1mix_ver2_alimeeting_recorr_v2.yaml \
    --gpuid "${GPUID:-1,2,3,4,5}"
