#!/usr/bin/env bash
# Small-set Recorr vs original SR-CorrNet probe: Aishell1Mix + AISHELL-4 overlap.
# Usage:
#   GPU=4 TAG=aishell1mix_2mix_recorr3000 CFG=... CKPT=... MANIFEST=... SCORE_SISDR=1 \
#     bash scripts/recorr/probe_ckpt_cer.sh
# Or run the full matrix with MODE=all (default when no TAG is set).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-4}"
export CUDA_VISIBLE_DEVICES="$GPU"
DEVICE="${DEVICE:-cuda:0}"

SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

PROBE="${PROBE:-${ROOT}/exp_local/probe_recorr_epoch1}"
RECORR_CFG="${RECORR_CFG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr.yaml}"
ORIG_CFG="${ORIG_CFG:-${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml}"
RECORR_CKPT="${RECORR_CKPT:-${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_recorr/model.pt}"
ORIG_CKPT="${ORIG_CKPT:-${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt}"
RECORR_TAG="${RECORR_TAG:-recorr_e1}"
ORIG_TAG="${ORIG_TAG:-orig25}"

run_one() {
  local tag="$1" cfg="$2" ckpt="$3" manifest="$4" score_sisdr="$5"
  local est="${PROBE}/est/${tag}"
  local hyp_raw="${PROBE}/hyp/${tag}_qwen.jsonl"
  local sep_lat="${PROBE}/lat/${tag}_sep.jsonl"
  local asr_lat="${PROBE}/lat/${tag}_asr.jsonl"
  local metrics="${PROBE}/metrics/${tag}.json"
  local per="${PROBE}/metrics/${tag}_per_sample.jsonl"
  mkdir -p "$est" "$(dirname "$hyp_raw")" "$(dirname "$sep_lat")" "$(dirname "$metrics")"

  echo "[sep] $tag"
  "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
    --manifest "$manifest" \
    --out_dir "$est" \
    --latency_jsonl "$sep_lat" \
    --config "$cfg" \
    --checkpoint "$ckpt" \
    --device "$DEVICE" \
    --overwrite \
    --no-warmup

  echo "[asr] $tag"
  "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
    --manifest "$manifest" \
    --est_dir "$est" \
    --hyp_jsonl "$hyp_raw" \
    --latency_jsonl "$asr_lat" \
    --batch_size 4 \
    --device "$DEVICE"

  # Score raw ASR. Do not blank/dedup hypotheses — that hides extra-stream
  # leakage and can delete a real speaker's text.
  local extra=()
  if [[ "$score_sisdr" == "1" ]]; then
    extra+=(--est_dir "$est")
  fi
  "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
    --manifest "$manifest" \
    --hyp_jsonl "$hyp_raw" \
    --latency_jsonl "$sep_lat" "$asr_lat" \
    --metrics_json "$metrics" \
    --per_sample_jsonl "$per" \
    "${extra[@]}"

  "$SEP_PYTHON" - <<PY
import json
m=json.load(open("${metrics}"))
sisdr=m.get("mean_si_sdr_db")
s=f" SI-SDR={sisdr:.2f}" if isinstance(sisdr,(int,float)) else ""
print(f"[score] ${tag}: n={m.get('num_examples')} cpCER={m.get('cp_cer_percent'):.2f}% hyp/ref={m.get('hyp_ref_char_ratio'):.2f}{s}")
PY
}

if [[ -n "${TAG:-}" ]]; then
  run_one "$TAG" "$CFG" "$CKPT" "$MANIFEST" "${SCORE_SISDR:-0}"
  exit 0
fi

WHICH="${WHICH:-both}"  # recorr | orig | both
echo "GPU=$GPU WHICH=$WHICH Recorr=$RECORR_CKPT Orig=$ORIG_CKPT"

if [[ "$WHICH" == "recorr" || "$WHICH" == "both" ]]; then
  for n in 2 3 4 5; do
    man="${PROBE}/manifests/aishell1mix_${n}mix.jsonl"
    run_one "aishell1mix_${n}mix_${RECORR_TAG}" "$RECORR_CFG" "$RECORR_CKPT" "$man" 1
  done
  for n in 2 3 4 5; do
    man="${PROBE}/manifests/aishell4ov_${n}mix.jsonl"
    run_one "aishell4ov_${n}mix_${RECORR_TAG}" "$RECORR_CFG" "$RECORR_CKPT" "$man" 0
  done
fi

if [[ "$WHICH" == "orig" || "$WHICH" == "both" ]]; then
  for n in 2 3 4 5; do
    man="${PROBE}/manifests/aishell1mix_${n}mix.jsonl"
    run_one "aishell1mix_${n}mix_${ORIG_TAG}" "$ORIG_CFG" "$ORIG_CKPT" "$man" 1
  done
  for n in 2 3 4 5; do
    man="${PROBE}/manifests/aishell4ov_${n}mix.jsonl"
    run_one "aishell4ov_${n}mix_${ORIG_TAG}" "$ORIG_CFG" "$ORIG_CKPT" "$man" 0
  done
fi

echo "==== done ===="
ls -l "${PROBE}/metrics"
