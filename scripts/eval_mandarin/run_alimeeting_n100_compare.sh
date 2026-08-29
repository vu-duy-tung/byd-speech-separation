#!/usr/bin/env bash
# RecorrNet-v2 vs SR-CorrNet (Aishell1mix clean_both) on ~100 AliMeeting Eval clips.
# Unknown-N: presence head decides stream count. CER only (no clean stems).
#
# Usage (from repo root):
#   CUDA_VISIBLE_DEVICES=4,5 bash scripts/eval_mandarin/run_alimeeting_n100_compare.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

RAW_ROOT="${RAW_ROOT:-${ROOT}/data/alimeeting}"
EVAL_ROOT="${EVAL_ROOT:-${ROOT}/data/alimeeting_eval_8k}"
MANIFEST="${MANIFEST:-${EVAL_ROOT}/manifests/eval_n100.jsonl}"
N_KEEP="${N_KEEP:-100}"
OVERWRITE="${OVERWRITE:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"

SR_CFG="${SR_CFG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml}"
SR_CKPT="${SR_CKPT:-${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt}"
RECORR_CFG="${RECORR_CFG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_v2.yaml}"
RECORR_CKPT="${RECORR_CKPT:-${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_recorr_v2/model.pt}"

SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

for f in "$SR_CKPT" "$RECORR_CKPT"; do
  [[ -f "$f" ]] || { echo "Missing checkpoint: $f" >&2; exit 2; }
done
[[ -x "$SEP_PYTHON" ]] || { echo "SEP_PYTHON not executable: $SEP_PYTHON" >&2; exit 2; }

if [[ ! -s "$MANIFEST" || "$OVERWRITE" == "1" ]]; then
  echo "Preparing AliMeeting Eval clips -> ${EVAL_ROOT}"
  prepare_flags=()
  if [[ "$OVERWRITE" == "1" ]]; then
    prepare_flags+=(--overwrite)
  fi
  "$SEP_PYTHON" scripts/eval_mandarin/prepare_alimeeting_eval_clips.py \
    --raw_root "$RAW_ROOT" \
    --out_root "$EVAL_ROOT" \
    --n_keep "$N_KEEP" \
    "${prepare_flags[@]}"
fi
[[ -s "$MANIFEST" ]] || { echo "Missing manifest: $MANIFEST" >&2; exit 2; }

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-4}"
if [[ ${#GPUS[@]} -eq 0 || -z "${GPUS[0]}" ]]; then
  GPUS=(4)
fi
SEP_GPU="${GPUS[0]}"
ASR_GPU="${GPUS[1]:-${GPUS[0]}}"

run_model() {
  local tag="$1"
  local cfg="$2"
  local ckpt="$3"
  local gpu="$4"
  local est_dir="exp_local/alimeeting-eval-n100/${tag}_est"
  local hyp_raw="runs_local/alimeeting_n100_${tag}_qwen_asr_hyp.jsonl"
  local hyp_guarded="runs_local/alimeeting_n100_${tag}_qwen_asr_hyp_guarded.jsonl"
  local sep_lat="runs_local/alimeeting_n100_${tag}_sep_latency.jsonl"
  local asr_lat="runs_local/alimeeting_n100_${tag}_qwen_asr_latency.jsonl"
  local metrics="runs_local/alimeeting_n100_${tag}_metrics.json"
  local per_sample="runs_local/alimeeting_n100_${tag}_per_sample.jsonl"
  local log="runs_local/alimeeting_n100_${tag}.log"
  local overwrite_flag=()
  if [[ "$OVERWRITE" == "1" ]]; then
    overwrite_flag=(--overwrite)
  fi
  mkdir -p "$(dirname "$est_dir")" runs_local
  echo "[start] ${tag} gpu=${gpu} ckpt=${ckpt}" | tee "$log"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
      --manifest "$MANIFEST" \
      --out_dir "$est_dir" \
      --latency_jsonl "$sep_lat" \
      --config "$cfg" \
      --checkpoint "$ckpt" \
      --device "$DEVICE" \
      "${overwrite_flag[@]}"

    "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
      --manifest "$MANIFEST" \
      --est_dir "$est_dir" \
      --hyp_jsonl "$hyp_raw" \
      --latency_jsonl "$asr_lat" \
      --batch_size "$BATCH_SIZE" \
      --device "$DEVICE" \
      --language Chinese

    "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
      --manifest "$MANIFEST" \
      --hyp_jsonl "$hyp_raw" \
      --out_hyp_jsonl "$hyp_guarded" \
      --max_chars_per_second 5.7 \
      --duplicate_similarity_threshold 0.85

    "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
      --manifest "$MANIFEST" \
      --hyp_jsonl "$hyp_guarded" \
      --latency_jsonl "$sep_lat" "$asr_lat" \
      --max_permutation_speakers 8 \
      --metrics_json "$metrics" \
      --per_sample_jsonl "$per_sample"
  ) >>"$log" 2>&1
}

echo "AliMeeting n${N_KEEP} unknown-N compare"
echo "manifest=${MANIFEST}"
echo "sr_ckpt=${SR_CKPT}"
echo "recorr_ckpt=${RECORR_CKPT}"
echo "sep_gpu=${SEP_GPU} asr_gpu=${ASR_GPU} (ASR runs after sep on same GPU per model)"

fail=0
# Run models sequentially on one GPU if only one is free; parallel if two+.
if [[ ${#GPUS[@]} -ge 2 ]]; then
  run_model "sr_corrnet" "$SR_CFG" "$SR_CKPT" "$SEP_GPU" &
  pid_sr=$!
  run_model "recorr_v2" "$RECORR_CFG" "$RECORR_CKPT" "$ASR_GPU" &
  pid_re=$!
  wait "$pid_sr" || fail=1
  wait "$pid_re" || fail=1
else
  run_model "sr_corrnet" "$SR_CFG" "$SR_CKPT" "$SEP_GPU" || fail=1
  run_model "recorr_v2" "$RECORR_CFG" "$RECORR_CKPT" "$SEP_GPU" || fail=1
fi

if [[ "$fail" != "0" ]]; then
  echo "A model job failed; see runs_local/alimeeting_n100_*.log" >&2
  exit 1
fi

"$SEP_PYTHON" scripts/eval_mandarin/pick_alimeeting_recorr_demos.py \
  --manifest "$MANIFEST" \
  --sr_per_sample runs_local/alimeeting_n100_sr_corrnet_per_sample.jsonl \
  --recorr_per_sample runs_local/alimeeting_n100_recorr_v2_per_sample.jsonl \
  --sr_est exp_local/alimeeting-eval-n100/sr_corrnet_est \
  --recorr_est exp_local/alimeeting-eval-n100/recorr_v2_est \
  --out_dir exp_local/alimeeting-eval-n100/demos \
  --out_json runs_local/alimeeting_n100_compare.json \
  --n_demos 5

echo
echo "==== AliMeeting n${N_KEEP} summary ===="
"$SEP_PYTHON" - <<'PY'
import json
from pathlib import Path
for tag in ("sr_corrnet", "recorr_v2"):
    p = Path(f"runs_local/alimeeting_n100_{tag}_metrics.json")
    if p.exists():
        m = json.load(p.open())
        print(f"{tag}: n={m.get('num_examples')} cpCER={m.get('cp_cer_percent'):.2f}% capped={m.get('cp_cer_capped_ref_percent'):.2f}%")
    else:
        print(f"missing {p}")
cmp = Path("runs_local/alimeeting_n100_compare.json")
if cmp.exists():
    print(cmp.read_text()[:2000])
PY
