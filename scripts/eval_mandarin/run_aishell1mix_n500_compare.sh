#!/usr/bin/env bash
# RecorrNet (from_ours best) vs SR-CorrNet on first 500 Aishell1Mix test clips per N.
# Uses GPUs 5,6,7 by default so training on 0-4 is left alone.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LIMIT="${LIMIT:-500}"
SPLIT="${SPLIT:-test}"
GPUS="${GPUS:-5,6,7}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

RECORR_CFG="${RECORR_CFG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_from_ours.yaml}"
RECORR_CKPT="${RECORR_CKPT:-${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_recorr_from_ours/model.pt}"
MODE_TAG="${MODE_TAG:-sr_corrnet_ss_recorr_from_ours_n500}"
NUM_SPEAKERS="${NUM_SPEAKERS:-1 2 3 4 5}"

mkdir -p runs_local exp_local
MASTER="runs_local/aishell1mix_n${LIMIT}_${MODE_TAG}.log"
echo "[eval] ckpt=$RECORR_CKPT limit=$LIMIT gpus=$GPUS" | tee "$MASTER"

# Slice manifests to the same first LIMIT ids used by --limit
for n in $NUM_SPEAKERS; do
  src="data-bin-mandarin/aishell1mix-${n}mix-8k-max-${SPLIT}/manifests/${SPLIT}.jsonl"
  dst="data-bin-mandarin/aishell1mix-${n}mix-8k-max-${SPLIT}/manifests/${SPLIT}_n${LIMIT}.jsonl"
  head -n "$LIMIT" "$src" > "$dst"
  echo "[prep] $dst $(wc -l < "$dst") rows" | tee -a "$MASTER"
done

run_one() {
  local n="$1"
  local gpu="$2"
  local DATASET="aishell1mix-${n}mix-8k-max-${SPLIT}"
  local MANIFEST="data-bin-mandarin/${DATASET}/manifests/${SPLIT}_n${LIMIT}.jsonl"
  local EST_DIR="exp_local/${DATASET}/${MODE_TAG}_est"
  local TAG="${DATASET}_${MODE_TAG}"
  local HYP_RAW="runs_local/${TAG}_qwen_asr_hyp.jsonl"
  local HYP_GUARDED="runs_local/${TAG}_qwen_asr_hyp_guarded.jsonl"
  local SEP_LAT="runs_local/${TAG}_sep_latency.jsonl"
  local ASR_LAT="runs_local/${TAG}_qwen_asr_latency.jsonl"
  local METRICS="runs_local/${TAG}_metrics.json"
  local PER_SAMPLE="runs_local/${TAG}_per_sample.jsonl"
  local LOG="runs_local/${TAG}.log"

  {
    echo "[start] N=${n} gpu=${gpu}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
      --manifest "$MANIFEST" \
      --out_dir "$EST_DIR" \
      --latency_jsonl "$SEP_LAT" \
      --config "$RECORR_CFG" \
      --checkpoint "$RECORR_CKPT" \
      --device "$DEVICE" \
      --overwrite

    "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
      --manifest "$MANIFEST" \
      --est_dir "$EST_DIR" \
      --hyp_jsonl "$HYP_RAW" \
      --latency_jsonl "$ASR_LAT" \
      --batch_size "$BATCH_SIZE" \
      --device "$DEVICE"

    "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
      --manifest "$MANIFEST" \
      --hyp_jsonl "$HYP_RAW" \
      --out_hyp_jsonl "$HYP_GUARDED" \
      --max_chars_per_second 5.7 \
      --duplicate_similarity_threshold 0.85

    # Silence-pad missing streams so SI-SDR can run if presence under-counts
    "$SEP_PYTHON" - <<PY
import json
from pathlib import Path
import numpy as np, soundfile as sf
n, man, est = ${n}, Path("${MANIFEST}"), Path("${EST_DIR}")
padded = 0
for line in man.open():
    row = json.loads(line)
    mix, sr = sf.read(row["mix_path"], dtype="float32")
    d = est / row["sample_id"]
    d.mkdir(parents=True, exist_ok=True)
    for k in range(1, n + 1):
        p = d / f"s{k}.wav"
        if not p.exists():
            sf.write(str(p), np.zeros(len(mix), dtype=np.float32), sr)
            padded += 1
print(f"padded_missing_streams={padded}")
PY

    "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
      --manifest "$MANIFEST" \
      --hyp_jsonl "$HYP_GUARDED" \
      --est_dir "$EST_DIR" \
      --latency_jsonl "$SEP_LAT" "$ASR_LAT" \
      --metrics_json "$METRICS" \
      --per_sample_jsonl "$PER_SAMPLE"

    "$SEP_PYTHON" - <<PY
import json
m = json.load(open("${METRICS}"))
print(
    f"${n}mix Recorr n500: cpCER={m.get('cp_cer_percent'):.2f}% "
    f"SI-SDR={m.get('mean_si_sdr_db'):.2f} SI-SDRi={m.get('mean_si_sdri_db'):.2f} "
    f"n={m.get('num_examples')}"
)
PY
  } 2>&1 | tee "$LOG"
}

fail=0
pending=()
pending_ns=()
idx=0
flush_wave() {
  local i
  for i in "${!pending[@]}"; do
    if ! wait "${pending[$i]}"; then
      echo "[error] ${pending_ns[$i]}mix failed" | tee -a "$MASTER"
      fail=1
    fi
  done
  pending=(); pending_ns=()
}
for n in $NUM_SPEAKERS; do
  gpu="${GPU_ARR[$((idx % ${#GPU_ARR[@]}))]}"
  echo "[launch] ${n}mix on GPU ${gpu}" | tee -a "$MASTER"
  run_one "$n" "$gpu" &
  pending+=("$!"); pending_ns+=("$n")
  idx=$((idx + 1))
  if (( ${#pending[@]} == ${#GPU_ARR[@]} )); then
    flush_wave
  fi
done
flush_wave
exit "$fail"
