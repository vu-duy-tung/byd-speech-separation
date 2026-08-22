#!/usr/bin/env bash
# SR_CorrNet_SS + Qwen3-ASR on aishell3-librimix-{N}mix-8k-max-bench30.
#
# Data: ./data-bin -> lite-multispeaker-separation/data-bin
#
# Usage (from repo root):
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval_mandarin/run_aishell3_librimix_bench30.sh
#
# Optional env:
#   NUM_SPEAKERS="2 3 4 5"   LENGTH_MODES="max"
#   OVERWRITE=1  SKIP_GUARD=1
#   CHECKPOINT=...  CONFIG=...
#   SEP_PYTHON=.venv/bin/python
#   ASR_PYTHON=/path/to/python-with-qwen-asr
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

NUM_SPEAKERS="${NUM_SPEAKERS:-2 3 4 5}"
LENGTH_MODES="${LENGTH_MODES:-max}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_GUARD="${SKIP_GUARD:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODE_TAG="sr_corrnet_ss"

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

if [[ ! -x "$SEP_PYTHON" ]]; then
  echo "SEP_PYTHON not executable: $SEP_PYTHON (run: uv sync --extra cu126)" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -d data-bin ]]; then
  echo "Missing data-bin/ (symlink to lite-multispeaker-separation/data-bin)" >&2
  exit 2
fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
if [[ ${#GPUS[@]} -eq 0 || -z "${GPUS[0]}" ]]; then
  GPUS=(0)
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#GPUS[@]}}"

run_one() {
  local n="$1"
  local length_mode="$2"
  local gpu="$3"

  local dataset="aishell3-librimix-${n}mix-8k-${length_mode}-bench30"
  local manifest="data-bin/${dataset}/manifests/test.jsonl"
  local tag="${dataset}_${MODE_TAG}"
  local est_dir="exp_local/${dataset}/${MODE_TAG}_est"
  local hyp_raw="runs_local/${tag}_qwen_asr_hyp.jsonl"
  local hyp_guarded="runs_local/${tag}_qwen_asr_hyp_guarded.jsonl"
  local sep_lat="runs_local/${tag}_sep_latency.jsonl"
  local asr_lat="runs_local/${tag}_qwen_asr_latency.jsonl"
  local metrics="runs_local/${tag}_metrics.json"
  local per_sample="runs_local/${tag}_per_sample.jsonl"
  local log="runs_local/${tag}.log"

  if [[ ! -f "$manifest" ]]; then
    echo "[skip] missing manifest: $manifest" | tee -a "$log"
    return 0
  fi

  mkdir -p "$(dirname "$est_dir")" runs_local
  local overwrite_flag=()
  if [[ "$OVERWRITE" == "1" ]]; then
    overwrite_flag=(--overwrite)
  fi

  echo "[start] gpu=${gpu} dataset=${dataset}" | tee "$log"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"

    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
      --manifest "$manifest" \
      --out_dir "$est_dir" \
      --latency_jsonl "$sep_lat" \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --device "$DEVICE" \
      "${overwrite_flag[@]}"

    "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
      --manifest "$manifest" \
      --est_dir "$est_dir" \
      --hyp_jsonl "$hyp_raw" \
      --latency_jsonl "$asr_lat" \
      --batch_size "$BATCH_SIZE" \
      --device "$DEVICE"

    local hyp_for_score="$hyp_raw"
    if [[ "$SKIP_GUARD" != "1" ]]; then
      "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
        --manifest "$manifest" \
        --hyp_jsonl "$hyp_raw" \
        --out_hyp_jsonl "$hyp_guarded" \
        --max_chars_per_second 5.7 \
        --duplicate_similarity_threshold 0.85
      hyp_for_score="$hyp_guarded"
    fi

    "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
      --manifest "$manifest" \
      --hyp_jsonl "$hyp_for_score" \
      --est_dir "$est_dir" \
      --latency_jsonl "$sep_lat" "$asr_lat" \
      --metrics_json "$metrics" \
      --per_sample_jsonl "$per_sample"

    echo "[done] ${metrics}"
  ) >>"$log" 2>&1
}

declare -a TASKS=()
for n in $NUM_SPEAKERS; do
  for length_mode in $LENGTH_MODES; do
    TASKS+=("${n}:${length_mode}")
  done
done

echo "Planning ${#TASKS[@]} jobs on GPUs [${GPUS[*]}] (max_parallel=${MAX_PARALLEL})"
echo "checkpoint=${CHECKPOINT}"
echo "SEP_PYTHON=${SEP_PYTHON}"
echo "ASR_PYTHON=${ASR_PYTHON}"

idx=0
fail=0
declare -a PIDS=()
declare -a PID_TAGS=()

wait_one_slot() {
  while [[ ${#PIDS[@]} -ge $MAX_PARALLEL ]]; do
    local new_pids=() new_tags=() i
    for i in "${!PIDS[@]}"; do
      local pid="${PIDS[$i]}"
      if kill -0 "$pid" 2>/dev/null; then
        new_pids+=("$pid"); new_tags+=("${PID_TAGS[$i]}")
      else
        if wait "$pid"; then echo "[ok] ${PID_TAGS[$i]}"
        else echo "[FAIL] ${PID_TAGS[$i]} (see runs_local/${PID_TAGS[$i]}.log)" >&2; fail=1; fi
      fi
    done
    PIDS=("${new_pids[@]}"); PID_TAGS=("${new_tags[@]}")
    if [[ ${#PIDS[@]} -ge $MAX_PARALLEL ]]; then sleep 5; fi
  done
}

for task in "${TASKS[@]}"; do
  n="${task%%:*}"; length_mode="${task##*:}"
  gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
  tag="aishell3-librimix-${n}mix-8k-${length_mode}-bench30_${MODE_TAG}"
  wait_one_slot
  run_one "$n" "$length_mode" "$gpu" &
  PIDS+=("$!"); PID_TAGS+=("$tag"); idx=$((idx + 1))
done

for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "[ok] ${PID_TAGS[$i]}"
  else echo "[FAIL] ${PID_TAGS[$i]} (see runs_local/${PID_TAGS[$i]}.log)" >&2; fail=1; fi
done

echo
echo "==== summary ===="
for task in "${TASKS[@]}"; do
  n="${task%%:*}"; length_mode="${task##*:}"
  metrics="runs_local/aishell3-librimix-${n}mix-8k-${length_mode}-bench30_${MODE_TAG}_metrics.json"
  if [[ -f "$metrics" ]]; then
    "$SEP_PYTHON" - "$metrics" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
lat=(m.get("latency") or {}).get("by_stage") or {}
sep=lat.get("separation") or {}; asr=lat.get("asr") or {}
print(f"{sys.argv[1]}: cpCER={m.get('cp_cer_percent'):.2f}% SI-SDR={m.get('mean_si_sdr_db'):.2f} SI-SDRi={m.get('mean_si_sdri_db'):.2f} "
      f"sep_wall={sep.get('median_wall_s')} asr_wall={asr.get('median_wall_s')}")
PY
  else
    echo "missing: $metrics"
  fi
done
exit "$fail"
