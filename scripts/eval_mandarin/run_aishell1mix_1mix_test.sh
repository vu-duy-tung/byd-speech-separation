#!/usr/bin/env bash
# SR_CorrNet_SS + Qwen3-ASR on Aishell1Mix 1mix mix_clean test (8 kHz).
# Metrics: cpCER, SI-SDR, SI-SDRi.
#
# Usage (from repo root):
#   CUDA_VISIBLE_DEVICES=4 bash scripts/eval_mandarin/run_aishell1mix_1mix_test.sh
#
# Optional env:
#   OVERWRITE=1  SKIP_GUARD=1  LIMIT=100
#   CHECKPOINT=...  CONFIG=...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

N_SPK="${N_SPK:-1}"
SPLIT="${SPLIT:-test}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_GUARD="${SKIP_GUARD:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODE_TAG="sr_corrnet_ss"
LIMIT_FLAG=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_FLAG=(--limit "$LIMIT")
fi

CONFIG="${CONFIG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_3spk.yaml}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_3spk/scratch_weights/best_model.pth}"

SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

DATASET="aishell1mix-${N_SPK}mix-8k-max-${SPLIT}"
DATA_ROOT="data-bin-mandarin/${DATASET}"
MANIFEST="${DATA_ROOT}/manifests/${SPLIT}.jsonl"
EST_DIR="exp_local/${DATASET}/${MODE_TAG}_est"
TAG="${DATASET}_${MODE_TAG}"
HYP_RAW="runs_local/${TAG}_qwen_asr_hyp.jsonl"
HYP_GUARDED="runs_local/${TAG}_qwen_asr_hyp_guarded.jsonl"
SEP_LAT="runs_local/${TAG}_sep_latency.jsonl"
ASR_LAT="runs_local/${TAG}_qwen_asr_latency.jsonl"
METRICS="runs_local/${TAG}_metrics.json"
PER_SAMPLE="runs_local/${TAG}_per_sample.jsonl"
LOG="runs_local/${TAG}.log"

mkdir -p runs_local "$(dirname "$EST_DIR")"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -x "$SEP_PYTHON" ]]; then
  echo "SEP_PYTHON not executable: $SEP_PYTHON" >&2
  exit 2
fi

echo "[prep] building 8 kHz manifest if needed"
"$SEP_PYTHON" scripts/eval_mandarin/prepare_aishell1mix_test_manifest.py \
  --n_spk "$N_SPK" \
  --split "$SPLIT" \
  --out_root "$DATA_ROOT" \
  "${LIMIT_FLAG[@]}"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing manifest after prep: $MANIFEST" >&2
  exit 2
fi

overwrite_flag=()
if [[ "$OVERWRITE" == "1" ]]; then
  overwrite_flag=(--overwrite)
fi

GPU="${CUDA_VISIBLE_DEVICES:-4}"
# if multiple GPUs listed, use the first for this single-job script
GPU="${GPU%%,*}"

{
  echo "[start] gpu=${GPU} dataset=${DATASET}"
  echo "checkpoint=${CHECKPOINT}"
  export CUDA_VISIBLE_DEVICES="${GPU}"

  "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
    --manifest "$MANIFEST" \
    --out_dir "$EST_DIR" \
    --latency_jsonl "$SEP_LAT" \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --device "$DEVICE" \
    "${overwrite_flag[@]}" \
    "${LIMIT_FLAG[@]}"

  "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
    --manifest "$MANIFEST" \
    --est_dir "$EST_DIR" \
    --hyp_jsonl "$HYP_RAW" \
    --latency_jsonl "$ASR_LAT" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE"

  HYP_FOR_SCORE="$HYP_RAW"
  if [[ "$SKIP_GUARD" != "1" ]]; then
    "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
      --manifest "$MANIFEST" \
      --hyp_jsonl "$HYP_RAW" \
      --out_hyp_jsonl "$HYP_GUARDED" \
      --max_chars_per_second 5.7 \
      --duplicate_similarity_threshold 0.85
    HYP_FOR_SCORE="$HYP_GUARDED"
  fi

  "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
    --manifest "$MANIFEST" \
    --hyp_jsonl "$HYP_FOR_SCORE" \
    --est_dir "$EST_DIR" \
    --latency_jsonl "$SEP_LAT" "$ASR_LAT" \
    --metrics_json "$METRICS" \
    --per_sample_jsonl "$PER_SAMPLE"

  echo "[done] ${METRICS}"
  "$SEP_PYTHON" - <<PY
import json, sys
m = json.load(open("${METRICS}"))
print(
    f"1mix: cpCER={m.get('cp_cer_percent'):.2f}% "
    f"SI-SDR={m.get('mean_si_sdr_db'):.2f} "
    f"SI-SDRi={m.get('mean_si_sdri_db'):.2f} "
    f"n={m.get('num_examples')}"
)
PY
} 2>&1 | tee "$LOG"
