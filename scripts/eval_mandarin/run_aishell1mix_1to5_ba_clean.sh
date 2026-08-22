#!/usr/bin/env bash
# Eval BA-CorrNet best ckpt on Aishell1Mix {1..5}mix_clean test.
# Metrics: SI-SDR, SI-SDRi, cpCER, presence accuracy.
#
# Usage (from repo root):
#   GPUS=2,3,4,5 bash scripts/eval_mandarin/run_aishell1mix_1to5_ba_clean.sh
#   LIMIT=50 OVERWRITE=1 GPUS=3 bash scripts/eval_mandarin/run_aishell1mix_1to5_ba_clean.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

NUM_SPEAKERS="${NUM_SPEAKERS:-1 2 3 4 5}"
SPLIT="${SPLIT:-test}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_GUARD="${SKIP_GUARD:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODE_TAG="${MODE_TAG:-sr_corrnet_ss_ba}"
GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"

CONFIG="${CONFIG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_ba.yaml}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_ba/scratch_weights/best_model.pth}"

SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

LIMIT_FLAG=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_FLAG=(--limit "$LIMIT")
fi
overwrite_flag=()
if [[ "$OVERWRITE" == "1" ]]; then
  overwrite_flag=(--overwrite)
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 2
fi

mkdir -p runs_local exp_local
SUMMARY="runs_local/aishell1mix_1to5_${MODE_TAG}_clean_summary.json"
MASTER_LOG="runs_local/aishell1mix_1to5_${MODE_TAG}_clean.log"

echo "[eval] ckpt=$CHECKPOINT" | tee "$MASTER_LOG"
echo "[eval] cfg=$CONFIG" | tee -a "$MASTER_LOG"
echo "[eval] N={$NUM_SPEAKERS} gpus=$GPUS (unknown N)" | tee -a "$MASTER_LOG"

# --- CPU prep (all N) ---
for n in $NUM_SPEAKERS; do
  DATASET="aishell1mix-${n}mix-8k-max-${SPLIT}"
  DATA_ROOT="data-bin-mandarin/${DATASET}"
  echo "[prep] ${DATASET}" | tee -a "$MASTER_LOG"
  "$SEP_PYTHON" scripts/eval_mandarin/prepare_aishell1mix_test_manifest.py \
    --n_spk "$n" \
    --split "$SPLIT" \
    --out_root "$DATA_ROOT" \
    "${LIMIT_FLAG[@]}"
done

run_one() {
  local n="$1"
  local gpu="$2"
  local DATASET="aishell1mix-${n}mix-8k-max-${SPLIT}"
  local DATA_ROOT="data-bin-mandarin/${DATASET}"
  local MANIFEST="${DATA_ROOT}/manifests/${SPLIT}.jsonl"
  local EST_DIR="exp_local/${DATASET}/${MODE_TAG}_est"
  local TAG="${DATASET}_${MODE_TAG}"
  local HYP_RAW="runs_local/${TAG}_qwen_asr_hyp.jsonl"
  local HYP_GUARDED="runs_local/${TAG}_qwen_asr_hyp_guarded.jsonl"
  local SEP_LAT="runs_local/${TAG}_sep_latency.jsonl"
  local ASR_LAT="runs_local/${TAG}_qwen_asr_latency.jsonl"
  local METRICS="runs_local/${TAG}_metrics.json"
  local PER_SAMPLE="runs_local/${TAG}_per_sample.jsonl"
  local PRES_JSONL="runs_local/${TAG}_presence.jsonl"
  local FULL="runs_local/${TAG}_full_metrics.json"
  local LOG="runs_local/${TAG}.log"

  {
    echo "[start] N=${n} gpu=${gpu} dataset=${DATASET}"
    echo "checkpoint=${CHECKPOINT}"
    export CUDA_VISIBLE_DEVICES="${gpu}"

    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
      --manifest "$MANIFEST" \
      --out_dir "$EST_DIR" \
      --latency_jsonl "$SEP_LAT" \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --device "$DEVICE" \
      "${overwrite_flag[@]}" \
      "${LIMIT_FLAG[@]}"

    "$SEP_PYTHON" scripts/eval_mandarin/eval_presence_aishell1mix.py \
      --manifest "$MANIFEST" \
      --out_jsonl "$PRES_JSONL" \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --device "$DEVICE" \
      "${LIMIT_FLAG[@]}"

    "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
      --manifest "$MANIFEST" \
      --est_dir "$EST_DIR" \
      --hyp_jsonl "$HYP_RAW" \
      --latency_jsonl "$ASR_LAT" \
      --batch_size "$BATCH_SIZE" \
      --device "$DEVICE"

    local HYP_FOR_SCORE="$HYP_RAW"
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

    "$SEP_PYTHON" - <<PY
import json
from pathlib import Path
import numpy as np

n = ${n}
metrics = json.loads(Path("${METRICS}").read_text())
pres = [json.loads(l) for l in Path("${PRES_JSONL}").open()]
pres_acc = float(np.mean([r["presence_accuracy"] for r in pres]))
slot_acc = float(np.mean([r["slot_acc_spk"] for r in pres]))
full = {
    "n_spk": n,
    "checkpoint": "${CHECKPOINT}",
    "config": "${CONFIG}",
    "dataset": "aishell1mix-${n}mix-8k-max-${SPLIT}",
    "num_examples": metrics.get("num_examples"),
    "cp_cer": metrics.get("cp_cer"),
    "cp_cer_percent": metrics.get("cp_cer_percent"),
    "mean_si_sdr_db": metrics.get("mean_si_sdr_db"),
    "mean_si_sdri_db": metrics.get("mean_si_sdri_db"),
    "presence_accuracy": pres_acc,
    "presence_accuracy_percent": 100.0 * pres_acc,
    "presence_accuracy_definition": "(sum(probs[1:1+max_n]>0.5)==n_spks) [training]",
    "presence_slot_accuracy_spk": slot_acc,
    "artifacts": {
        "metrics_json": "${METRICS}",
        "presence_jsonl": "${PRES_JSONL}",
        "per_sample": "${PER_SAMPLE}",
    },
}
Path("${FULL}").write_text(json.dumps(full, indent=2), encoding="utf-8")
print(
    f"${n}mix: cpCER={full['cp_cer_percent']:.2f}% "
    f"SI-SDR={full['mean_si_sdr_db']:.2f} "
    f"SI-SDRi={full['mean_si_sdri_db']:.2f} "
    f"PresAcc={100.0*pres_acc:.2f}% "
    f"n={full['num_examples']}"
)
print(f"[done] ${FULL}")
PY
  } 2>&1 | tee "$LOG"
}

pids=()
ns=()
idx=0
for n in $NUM_SPEAKERS; do
  gpu="${GPU_ARR[$((idx % ${#GPU_ARR[@]}))]}"
  echo "[launch] ${n}mix on GPU ${gpu}" | tee -a "$MASTER_LOG"
  run_one "$n" "$gpu" &
  pids+=("$!")
  ns+=("$n")
  idx=$((idx + 1))
done

fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "[error] ${ns[$i]}mix failed (pid=${pids[$i]})" | tee -a "$MASTER_LOG"
    fail=1
  fi
done

NUM_SPEAKERS="$NUM_SPEAKERS" MODE_TAG="$MODE_TAG" SPLIT="$SPLIT" \
CHECKPOINT="$CHECKPOINT" CONFIG="$CONFIG" SUMMARY="$SUMMARY" \
"$SEP_PYTHON" - <<'PY' | tee -a "$MASTER_LOG"
import json, os
from pathlib import Path
ns = os.environ["NUM_SPEAKERS"].split()
mode = os.environ["MODE_TAG"]
split = os.environ["SPLIT"]
rows = []
for n in ns:
    p = Path(f"runs_local/aishell1mix-{n}mix-8k-max-{split}_{mode}_full_metrics.json")
    if not p.is_file():
        rows.append({"n_spk": int(n), "missing": True})
        continue
    m = json.loads(p.read_text())
    rows.append(m)
    print(
        f"{n}mix: cpCER={m.get('cp_cer_percent'):.2f}% "
        f"SI-SDR={m.get('mean_si_sdr_db'):.2f} "
        f"SI-SDRi={m.get('mean_si_sdri_db'):.2f} "
        f"PresAcc={m.get('presence_accuracy_percent'):.2f}% "
        f"n={m.get('num_examples')}"
    )
out = {
    "checkpoint": os.environ["CHECKPOINT"],
    "config": os.environ["CONFIG"],
    "kind": "mix_clean",
    "split": split,
    "results": rows,
}
summary = Path(os.environ["SUMMARY"])
summary.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[summary] {summary}")
PY

exit "$fail"
