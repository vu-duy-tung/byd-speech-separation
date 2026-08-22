#!/usr/bin/env bash
# SR_CorrNet_SS CSS + Qwen3-ASR on original AISHELL-4 TEST sessions.
#
# Data source: /data/mino/AISHELL-4/test (full meetings, not n-mix clip buckets).
# Prepared under: ./data-bin-mandarin/aishell4-original/sessions_8k
#
# Separation uses LibriCSS-style continuous speech separation:
#   window = 1.2s history + 0.8s center + 0.4s future, hop = 0.8s, overlap stitch.
# (The private CSS engine was dropped from this SS-only tree; we reimplement the
#  paper's sliding-window scheme on top of SSInference.process_waveform.)
#
# CER only (no clean stems).
#
# Usage (from repo root):
#   CUDA_VISIBLE_DEVICES=4,5 bash scripts/eval_mandarin/run_aishell4_original_test.sh
#
# Note: GPUs 0-3 are often occupied by other jobs on this host; prefer 4-7.
#
# Optional env:
#   PREPARE=1  OVERWRITE=1  SKIP_GUARD=1
#   MAX_N_SPKS=5
#   ASR_CHUNK_S=30  MAX_NEW_TOKENS=256
#   LIMIT=1   # debug: first N sessions only
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

AISHELL4_TEST="${AISHELL4_TEST:-/data/mino/AISHELL-4/test}"
EVAL_ROOT="${EVAL_ROOT:-data-bin-mandarin/aishell4-original/sessions_8k}"
MANIFEST="${MANIFEST:-${EVAL_ROOT}/manifests/test_sessions.jsonl}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_GUARD="${SKIP_GUARD:-0}"
PREPARE="${PREPARE:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
# Var-spk checkpoint: dynamic attractor presence per CSS window.
MAX_N_SPKS="${MAX_N_SPKS:-5}"
ASR_CHUNK_S="${ASR_CHUNK_S:-30}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
LIMIT="${LIMIT:-}"
MODE_TAG="${MODE_TAG:-sr_corrnet_ss_css}"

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
  echo "SEP_PYTHON not executable: $SEP_PYTHON" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -d "$AISHELL4_TEST/wav" || ! -d "$AISHELL4_TEST/TextGrid" ]]; then
  echo "Missing original AISHELL-4 test under ${AISHELL4_TEST} (need wav/ and TextGrid/)" >&2
  exit 2
fi

# Warn when selected GPUs look nearly full (common OOM cause on this host).
if command -v nvidia-smi >/dev/null 2>&1; then
  IFS=',' read -r -a _gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
  for g in "${_gpus[@]}"; do
    [[ -z "$g" ]] && continue
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null | head -1 | tr -d ' ')"
    if [[ -n "${free_mib:-}" && "$free_mib" =~ ^[0-9]+$ && "$free_mib" -lt 20000 ]]; then
      echo "[warn] GPU ${g} has only ${free_mib} MiB free; CSS may OOM. Prefer CUDA_VISIBLE_DEVICES=4,5,..." >&2
    fi
  done
fi

need_prepare=0
if [[ "$PREPARE" == "1" || ! -s "$MANIFEST" ]]; then
  need_prepare=1
fi
if [[ "$need_prepare" == "1" ]]; then
  echo "Preparing original AISHELL-4 sessions -> ${EVAL_ROOT}"
  prepare_flags=()
  if [[ "$OVERWRITE" == "1" || "$PREPARE" == "1" ]]; then
    prepare_flags+=(--overwrite)
  fi
  "$SEP_PYTHON" scripts/eval_mandarin/prepare_aishell4_original_sessions.py \
    --aishell4_test "$AISHELL4_TEST" \
    --out_root "$EVAL_ROOT" \
    "${prepare_flags[@]}"
fi

if [[ ! -s "$MANIFEST" ]]; then
  echo "Missing session manifest: $MANIFEST" >&2
  exit 2
fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
if [[ ${#GPUS[@]} -eq 0 || -z "${GPUS[0]}" ]]; then
  GPUS=(0)
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#GPUS[@]}}"

# Shard sessions across GPUs (one long meeting per worker).
mapfile -t SESSION_IDS < <("$SEP_PYTHON" - "$MANIFEST" <<'PY'
import json,sys
for line in open(sys.argv[1], encoding="utf-8"):
    line=line.strip()
    if line:
        print(json.loads(line)["sample_id"])
PY
)
if [[ -n "$LIMIT" ]]; then
  SESSION_IDS=("${SESSION_IDS[@]:0:$LIMIT}")
fi
if [[ ${#SESSION_IDS[@]} -eq 0 ]]; then
  echo "No sessions in $MANIFEST" >&2
  exit 2
fi

TAG="aishell4_original_css_${MODE_TAG}"
EST_DIR="exp_local/aishell4-original-css/${MODE_TAG}_est"
HYP_RAW="runs_local/${TAG}_qwen_asr_hyp.jsonl"
HYP_GUARDED="runs_local/${TAG}_qwen_asr_hyp_guarded.jsonl"
SEP_LAT="runs_local/${TAG}_sep_latency.jsonl"
ASR_LAT="runs_local/${TAG}_qwen_asr_latency.jsonl"
METRICS="runs_local/${TAG}_metrics.json"
PER_SAMPLE="runs_local/${TAG}_per_sample.jsonl"
SHARD_DIR="runs_local/${TAG}_shards"
mkdir -p "$EST_DIR" runs_local "$SHARD_DIR"

# Build per-GPU shard manifests.
"$SEP_PYTHON" - "$MANIFEST" "$SHARD_DIR" "${#GPUS[@]}" "${LIMIT:-}" <<'PY'
import json, sys
from pathlib import Path
manifest, shard_dir, n_gpus, limit = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows=[]
for line in open(manifest, encoding="utf-8"):
    line=line.strip()
    if line:
        rows.append(json.loads(line))
if limit:
    rows=rows[:int(limit)]
shard_dir.mkdir(parents=True, exist_ok=True)
shards=[[] for _ in range(n_gpus)]
for i, row in enumerate(rows):
    shards[i % n_gpus].append(row)
for i, shard in enumerate(shards):
    path = shard_dir / f"sessions_gpu{i}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in shard:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"shard{i}: {len(shard)} sessions -> {path}")
PY

run_sep_shard() {
  local shard_idx="$1"
  local gpu="$2"
  local shard_manifest="${SHARD_DIR}/sessions_gpu${shard_idx}.jsonl"
  local lat="${SHARD_DIR}/sep_latency_gpu${shard_idx}.jsonl"
  local log="${SHARD_DIR}/sep_gpu${shard_idx}.log"
  if [[ ! -s "$shard_manifest" ]]; then
    echo "[skip] empty shard $shard_manifest" | tee "$log"
    : > "$lat"
    return 0
  fi
  local overwrite_flag=()
  if [[ "$OVERWRITE" == "1" ]]; then
    overwrite_flag=(--overwrite)
  fi
  echo "[start sep] gpu=${gpu} shard=${shard_idx}" | tee "$log"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    # Avoid OpenMP/BLAS oversubscription (was ~145 threads/proc → multi-hour RTF).
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
    export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"
    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate_css.py \
      --manifest "$shard_manifest" \
      --out_dir "$EST_DIR" \
      --latency_jsonl "$lat" \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --max_n_spks "$MAX_N_SPKS" \
      --presence_thres "${PRESENCE_THRES:-0.5}" \
      --device "$DEVICE" \
      "${overwrite_flag[@]}"
  ) >>"$log" 2>&1
}

echo "Planning CSS on ${#SESSION_IDS[@]} sessions / GPUs [${GPUS[*]}] (max_parallel=${MAX_PARALLEL})"
echo "aishell4_test=${AISHELL4_TEST}"
echo "eval_root=${EVAL_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "css=1.2/0.8/0.4 max_n_spks=${MAX_N_SPKS} (unknown N)"

fail=0
declare -a PIDS=()
declare -a PID_TAGS=()
for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  tag="sep_gpu${i}"
  run_sep_shard "$i" "$gpu" &
  PIDS+=("$!"); PID_TAGS+=("$tag")
done
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "[ok] ${PID_TAGS[$i]}"
  else
    echo "[FAIL] ${PID_TAGS[$i]} (see ${SHARD_DIR}/sep_gpu${i}.log)" >&2
    fail=1
  fi
done
if [[ "$fail" != "0" ]]; then
  exit 1
fi

# Merge sep latency
: > "$SEP_LAT"
for i in "${!GPUS[@]}"; do
  lat="${SHARD_DIR}/sep_latency_gpu${i}.jsonl"
  if [[ -s "$lat" ]]; then
    cat "$lat" >> "$SEP_LAT"
  fi
done

# Build active manifest (LIMIT-aware) for ASR/score
ACTIVE_MANIFEST="${SHARD_DIR}/sessions_active.jsonl"
: > "$ACTIVE_MANIFEST"
for i in "${!GPUS[@]}"; do
  shard="${SHARD_DIR}/sessions_gpu${i}.jsonl"
  if [[ -s "$shard" ]]; then
    cat "$shard" >> "$ACTIVE_MANIFEST"
  fi
done

echo "[start asr] streams=${MAX_N_SPKS} chunk_s=${ASR_CHUNK_S}"
# ASR on first free GPU (or GPU0 of the visible set)
ASR_GPU="${GPUS[0]}"
(
  export CUDA_VISIBLE_DEVICES="${ASR_GPU}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
  export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"
  "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
    --manifest "$ACTIVE_MANIFEST" \
    --est_dir "$EST_DIR" \
    --hyp_jsonl "$HYP_RAW" \
    --latency_jsonl "$ASR_LAT" \
    --num_streams "$MAX_N_SPKS" \
    --chunk_s "$ASR_CHUNK_S" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE"
) 2>&1 | tee "runs_local/${TAG}_asr.log"

HYP_FOR_SCORE="$HYP_RAW"
if [[ "$SKIP_GUARD" != "1" ]]; then
  "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
    --manifest "$ACTIVE_MANIFEST" \
    --hyp_jsonl "$HYP_RAW" \
    --out_hyp_jsonl "$HYP_GUARDED" \
    --max_chars_per_second 0 \
    --duplicate_similarity_threshold 0.85
  HYP_FOR_SCORE="$HYP_GUARDED"
fi

"$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
  --manifest "$ACTIVE_MANIFEST" \
  --hyp_jsonl "$HYP_FOR_SCORE" \
  --latency_jsonl "$SEP_LAT" "$ASR_LAT" \
  --max_permutation_speakers 8 \
  --metrics_json "$METRICS" \
  --per_sample_jsonl "$PER_SAMPLE"

echo
echo "==== summary (CER only; original AISHELL-4 CSS) ===="
if [[ -f "$METRICS" ]]; then
  "$SEP_PYTHON" - "$METRICS" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
sa=m.get("sa_cer_percent")
sa_s=f" saCER={sa:.2f}%" if isinstance(sa,(int,float)) else ""
print(f"{sys.argv[1]}: n={m.get('num_examples')} cpCER={m.get('cp_cer_percent'):.2f}% capped={m.get('cp_cer_capped_ref_percent'):.2f}%{sa_s}")
PY
else
  echo "missing: $METRICS"
  exit 1
fi
