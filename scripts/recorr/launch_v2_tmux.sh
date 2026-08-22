#!/bin/bash
# RecorrNet-v2: staged smoke then WSJ-init FT, inside tmux session sr_corrnet.
set -euo pipefail
ROOT=/data/mino/BYD/SR_CorrNet_SS
cd "$ROOT"
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
export NCCL_CUMEM_ENABLE=0
export TORCH_NCCL_ENABLE_MONITORING=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export WANDB_MODE=offline

LOG=runs_local/recorr_v2_wsj_launch.log
mkdir -p runs_local
exec > >(tee -a "$LOG") 2>&1

echo "===== $(date -Is) RecorrNet-v2 WSJ-init launch ====="

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  echo "[1/3] unit smoke on cuda:5"
  .venv/bin/python scripts/recorr/test_recorr_v2.py cuda:5

  echo "[2/3] engine smoke (v2_smoke yaml, 1 GPU)"
  .venv/bin/python scripts/recorr/smoke_v2_progress.py
else
  echo "[1/3][2/3] SKIP_SMOKE=1 — unit + engine smoke already passed"
fi

echo "[3/3] archive previous clean_both-init scratch, start WSJ-init FT"
SCRATCH=sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_recorr_v2/scratch_weights
if [[ -f "$SCRATCH/latest.pth" ]]; then
  BAK="${SCRATCH}_from_clean_both_$(date +%Y%m%d_%H%M%S)"
  echo "moving $SCRATCH -> $BAK"
  mv "$SCRATCH" "$BAK"
  mkdir -p "$SCRATCH"
fi

echo "starting full FT on GPUs ${GPUID:-0,1,2,3,4}"
exec bash scripts/recorr/train_v2.sh
