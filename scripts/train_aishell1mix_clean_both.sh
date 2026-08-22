#!/usr/bin/env bash
# Fine-tune SR-CorrNet on Aishell1Mix clean+both with N-weighted sampling.
# Usage:
#   bash scripts/train_aishell1mix_clean_both.sh          # GPU 0
#   bash scripts/train_aishell1mix_clean_both.sh 4,5,6,7  # DDP on 4 GPUs
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GPU="${1:-0}"
CONFIG="1ch_aishell1mix_var_2_5spk_clean_both.yaml"
PY="${ROOT}/.venv/bin/python"
[[ -x "$PY" ]] || PY="$(command -v python)"
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"

LOG_ROOT="sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_clean_both"
CKPT_DIR="${LOG_ROOT}/scratch_weights"
TB_DIR="${LOG_ROOT}/tensorboard"
TRAIN_LOG="${LOG_ROOT}/train_console.log"
mkdir -p "$LOG_ROOT"

count_wavs() {
  local d="$1"
  [[ -d "$d" ]] || { echo 0; return; }
  # fast count of *.wav (avoid ls on huge dirs when possible)
  find "$d" -maxdepth 1 -type f -name '*.wav' 2>/dev/null | wc -l
}

check_ready() {
  local missing=0
  local n split kind expect have d ref
  for n in 1 2 3 4 5; do
    for split in train dev test; do
      if [[ "$n" -eq 1 ]]; then
        kinds=(both)
      else
        kinds=(clean both)
      fi
      for kind in "${kinds[@]}"; do
        d="data-bin-mandarin/aishell1mix/Aishell1Mix${n}/wav16k/max/${split}/mix_${kind}"
        if [[ "$n" -eq 1 ]]; then
          case "$split" in
            train) expect=54500 ;;
            dev) expect=5000 ;;
            test) expect=3000 ;;
          esac
        else
          expect=$(count_wavs "data-bin-mandarin/aishell1mix/Aishell1Mix${n}/wav16k/max/${split}/mix_clean")
        fi
        have=$(count_wavs "$d")
        if [[ "$expect" -le 0 ]] || [[ "$have" -lt "$expect" ]]; then
          printf '  INCOMPLETE Mix%d/%s/mix_%s: %s / %s\n' "$n" "$split" "$kind" "$have" "$expect"
          missing=1
        fi
      done
    done
  done
  return "$missing"
}

echo "[1/3] Waiting for mix_both data (counts must match mix_clean)..."
ready=0
for attempt in $(seq 1 10000); do
  if check_ready; then
    ready=1
    break
  fi
  # show gen processes if any
  if (( attempt == 1 || attempt % 6 == 0 )); then
    echo "  ... still generating (poll #${attempt}). Logs: exp_local/data_gen/generate_mix_both_*.log"
    pgrep -af 'generate_aishell1mix_both.py' | grep -v pgrep | head -3 || true
  fi
  sleep 30
done
if [[ "$ready" -ne 1 ]]; then
  echo "ERROR: data still incomplete after long wait."
  exit 1
fi
echo "  All mix_clean / mix_both splits ready."

echo "[2/3] Building SCPs (1mix ≈10% of Concat before N-weights)..."
"$PY" data/create_scp/generate_aishell1mix_scp_clean_both.py --one_mix_ratio 0.10

if [[ -d "$CKPT_DIR" ]] && ls "$CKPT_DIR"/*.pth >/dev/null 2>&1; then
  echo "WARNING: $CKPT_DIR already has checkpoints (will RESUME, not re-init from WSJ)."
  echo "         Remove that folder first if you want a fresh init_from English ckpt."
fi

echo "[3/3] Launching train on GPU(s)=$GPU"
echo "  TensorBoard: tensorboard --logdir $TB_DIR --port 6006"
echo "  Console log: $TRAIN_LOG  (also streamed here)"
echo "  Mid-valid every 20k steps → best_model.pth / latest.pth"
echo "------------------------------------------------------------"

# Stream tqdm + loguru to terminal and a file (line-buffered).
# stdbuf keeps progress bars updating when piped through tee.
set +e
stdbuf -oL -eL "$PY" -u run.py \
  --model SR_CorrNet_SS \
  --engine_mode train \
  --config "$CONFIG" \
  --gpuid "$GPU" \
  2>&1 | tee -a "$TRAIN_LOG"
rc=${PIPESTATUS[0]}
exit "$rc"
