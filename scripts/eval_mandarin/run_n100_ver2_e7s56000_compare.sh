#!/usr/bin/env bash
# Current Recorr best (ver2+Ali e7s56000) vs old Recorr e7 (Aishell-only) vs SR-CorrNet.
# Aishell1Mix ver2: 100 clips per mix (50 clean + 50 both) + AliMeeting eval n100.
# GPUs default 6,7 so training on 1-5 is left alone.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPUS="${GPUS:-6,7}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
OVERWRITE="${OVERWRITE:-1}"
SEP_PYTHON="${SEP_PYTHON:-${ROOT}/.venv/bin/python}"
if [[ -z "${ASR_PYTHON:-}" ]]; then
  if [[ -x /data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python ]]; then
    ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
  else
    ASR_PYTHON="$SEP_PYTHON"
  fi
fi

SR_CFG="${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml"
SR_CKPT="${ROOT}/sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt"
OLD_CFG="${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_v2.yaml"
OLD_CKPT="${ROOT}/sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_recorr_v2/scratch_weights/epoch.0007.pth"
NEW_CFG="${ROOT}/sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_ver2_alimeeting_recorr_v2.yaml"
NEW_CKPT="${ROOT}/exp_local/eval_snapshots/recorr_ver2_ali_e7s56000/model.pt"

AISHELL_MAN="${ROOT}/data-bin-mandarin/aishell1mix_ver2_n100_per_mix/manifests/test_n100.jsonl"
ALI_MAN="${ROOT}/data/alimeeting_eval_8k/manifests/eval_n100_headset.jsonl"
ALI_MAN_CER="${ROOT}/data/alimeeting_eval_8k/manifests/eval_n100.jsonl"

mkdir -p runs_local exp_local
MASTER="runs_local/n100_ver2_e7s56000_compare.log"
echo "[eval] $(date) gpus=$GPUS ckpt=$NEW_CKPT" | tee "$MASTER"

[[ -f "$NEW_CKPT" ]] || { echo "Missing snapshot $NEW_CKPT" >&2; exit 2; }
[[ -f "$OLD_CKPT" ]] || { echo "Missing old e7 $OLD_CKPT" >&2; exit 2; }
[[ -f "$SR_CKPT" ]] || { echo "Missing SR ckpt $SR_CKPT" >&2; exit 2; }

echo "[prep] aishell ver2 100/mix" | tee -a "$MASTER"
"$SEP_PYTHON" scripts/eval_mandarin/prepare_aishell1mix_ver2_n100.py \
  --per_n 100 --out_root data-bin-mandarin/aishell1mix_ver2_n100_per_mix
echo "[prep] alimeeting headset stems" | tee -a "$MASTER"
"$SEP_PYTHON" scripts/eval_mandarin/attach_alimeeting_eval_headset.py \
  --manifest "$ALI_MAN_CER" --out_manifest "$ALI_MAN"
[[ -s "$AISHELL_MAN" ]] || { echo "Missing $AISHELL_MAN" >&2; exit 2; }

run_job() {
  local tag="$1" cfg="$2" ckpt="$3" man="$4" est_dir="$5" gpu="$6" do_pad="$7"
  local JOB="$tag"
  local HYP_RAW="runs_local/${JOB}_qwen_asr_hyp.jsonl"
  local HYP_GUARDED="runs_local/${JOB}_qwen_asr_hyp_guarded.jsonl"
  local SEP_LAT="runs_local/${JOB}_sep_latency.jsonl"
  local ASR_LAT="runs_local/${JOB}_qwen_asr_latency.jsonl"
  local METRICS="runs_local/${JOB}_metrics.json"
  local PER_SAMPLE="runs_local/${JOB}_per_sample.jsonl"
  local COUNT="runs_local/${JOB}_count.jsonl"
  local LOG="runs_local/${JOB}.log"
  local ow=()
  [[ "$OVERWRITE" == "1" ]] && ow=(--overwrite)
  {
    echo "[start] tag=${tag} gpu=${gpu}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    "$SEP_PYTHON" scripts/eval_mandarin/infer_separate.py \
      --manifest "$man" --out_dir "$est_dir" --latency_jsonl "$SEP_LAT" \
      --config "$cfg" --checkpoint "$ckpt" --device "$DEVICE" "${ow[@]}"
    "$ASR_PYTHON" scripts/eval_mandarin/infer_qwen_asr.py \
      --manifest "$man" --est_dir "$est_dir" --hyp_jsonl "$HYP_RAW" \
      --latency_jsonl "$ASR_LAT" --batch_size "$BATCH_SIZE" --device "$DEVICE" \
      --language Chinese
    "$SEP_PYTHON" scripts/eval_mandarin/postprocess_hypotheses.py \
      --manifest "$man" --hyp_jsonl "$HYP_RAW" --out_hyp_jsonl "$HYP_GUARDED" \
      --max_chars_per_second 5.7 --duplicate_similarity_threshold 0.85
    "$SEP_PYTHON" - <<PY
import json
from pathlib import Path
import numpy as np, soundfile as sf
man, est = Path("${man}"), Path("${est_dir}")
count_path = Path("${COUNT}")
do_pad = "${do_pad}" == "1"
padded = n_exact = n_tot = 0
with count_path.open("w") as fout:
    for line in man.open():
        row = json.loads(line)
        n_true = int(row.get("num_speakers") or len(row.get("sources") or []))
        d = est / row["sample_id"]
        d.mkdir(parents=True, exist_ok=True)
        n_est = len(sorted(d.glob("s*.wav")))
        n_tot += 1
        n_exact += int(n_est == n_true)
        fout.write(json.dumps({"sample_id": row["sample_id"], "n_true": n_true, "n_est": n_est, "kind": row.get("kind")}) + "\n")
        if do_pad:
            mix, sr = sf.read(row["mix_path"], dtype="float32")
            for k in range(1, n_true + 1):
                p = d / f"s{k}.wav"
                if not p.exists():
                    sf.write(str(p), np.zeros(len(mix), dtype=np.float32), sr)
                    padded += 1
print(f"count_acc={n_exact}/{n_tot} padded={padded}")
PY
    "$SEP_PYTHON" scripts/eval_mandarin/score_multispeaker.py \
      --manifest "$man" --hyp_jsonl "$HYP_GUARDED" --est_dir "$est_dir" \
      --latency_jsonl "$SEP_LAT" "$ASR_LAT" --max_permutation_speakers 8 \
      --metrics_json "$METRICS" --per_sample_jsonl "$PER_SAMPLE"
    "$SEP_PYTHON" - <<PY
import json
m = json.load(open("${METRICS}"))
print(f"[done] ${tag} n={m.get('num_examples')} cpCER={m.get('cp_cer_percent'):.2f}% SI-SDR={m.get('mean_si_sdr_db')} SI-SDRi={m.get('mean_si_sdri_db')}")
PY
  } 2>&1 | tee "$LOG"
}

wait_all() {
  local fail=0
  local p
  for p in "$@"; do
    wait "$p" || fail=1
  done
  return "$fail"
}

fail=0
echo "[wave] aishell: new+e7" | tee -a "$MASTER"
run_job "aishell_ver2pm100_recorr_e7s56000" "$NEW_CFG" "$NEW_CKPT" "$AISHELL_MAN" \
  "exp_local/aishell1mix_ver2_n100_per_mix/recorr_e7s56000_est" "${GPU_ARR[0]}" 1 &
pid_a=$!
run_job "aishell_ver2pm100_recorr_e7" "$OLD_CFG" "$OLD_CKPT" "$AISHELL_MAN" \
  "exp_local/aishell1mix_ver2_n100_per_mix/recorr_e7_est" "${GPU_ARR[1]:-${GPU_ARR[0]}}" 1 &
pid_b=$!
wait_all "$pid_a" "$pid_b" || fail=1

echo "[wave] aishell SR + alimeeting new" | tee -a "$MASTER"
run_job "aishell_ver2pm100_sr" "$SR_CFG" "$SR_CKPT" "$AISHELL_MAN" \
  "exp_local/aishell1mix_ver2_n100_per_mix/sr_est" "${GPU_ARR[0]}" 1 &
pid_a=$!
run_job "alimeeting_n100_recorr_e7s56000" "$NEW_CFG" "$NEW_CKPT" "$ALI_MAN" \
  "exp_local/alimeeting-eval-n100/recorr_e7s56000_est" "${GPU_ARR[1]:-${GPU_ARR[0]}}" 1 &
pid_b=$!
wait_all "$pid_a" "$pid_b" || fail=1

echo "[wave] alimeeting SR + old e7" | tee -a "$MASTER"
run_job "alimeeting_n100_sr_headset_pad" "$SR_CFG" "$SR_CKPT" "$ALI_MAN" \
  "exp_local/alimeeting-eval-n100/sr_headset_pad_est" "${GPU_ARR[0]}" 1 &
pid_a=$!
run_job "alimeeting_n100_e7_headset_pad" "$OLD_CFG" "$OLD_CKPT" "$ALI_MAN" \
  "exp_local/alimeeting-eval-n100/e7_headset_pad_est" "${GPU_ARR[1]:-${GPU_ARR[0]}}" 1 &
pid_b=$!
wait_all "$pid_a" "$pid_b" || fail=1

echo "[eval done] fail=$fail $(date)" | tee -a "$MASTER"
"$SEP_PYTHON" - <<'PY' | tee -a "$MASTER"
import json
from pathlib import Path
from collections import Counter

def load(p):
    p = Path(p)
    return json.load(p.open()) if p.exists() else None

def count_acc(path):
    p = Path(path)
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.open() if l.strip()]
    if not rows:
        return None
    exact = sum(r["n_est"] == r["n_true"] for r in rows)
    mean_n = sum(r["n_est"] for r in rows) / len(rows)
    dist = Counter(r["n_est"] for r in rows)
    return exact / len(rows), mean_n, dict(sorted(dist.items())), rows

def fmt(m, key, pct=False):
    if not m or m.get(key) is None:
        return "—"
    v = m[key]
    return f"{v:.2f}" + ("%" if pct else "")

print("\n==== Aishell1Mix ver2 100/mix (50 clean + 50 both; unknown-N) ====")
print(f"{'tag':<28} {'cpCER':>8} {'SI-SDR':>8} {'SI-SDRi':>8} {'cnt%':>6} {'meanN':>6}")
for tag, label in (
    ("aishell_ver2pm100_sr", "SR-CorrNet"),
    ("aishell_ver2pm100_recorr_e7", "Recorr e7 (Aishell-only)"),
    ("aishell_ver2pm100_recorr_e7s56000", "Recorr e7s56000 (ver2+Ali)"),
):
    m = load(f"runs_local/{tag}_metrics.json")
    c = count_acc(f"runs_local/{tag}_count.jsonl")
    cnt = f"{100*c[0]:.0f}" if c else "—"
    mean_n = f"{c[1]:.2f}" if c else "—"
    print(f"{label:<28} {fmt(m,'cp_cer_percent',True):>8} {fmt(m,'mean_si_sdr_db'):>8} {fmt(m,'mean_si_sdri_db'):>8} {cnt:>6} {mean_n:>6}")

print("\nper-N cpCER / SI-SDR / SI-SDRi")
man = [json.loads(l) for l in Path("data-bin-mandarin/aishell1mix_ver2_n100_per_mix/manifests/test_n100.jsonl").open()]
id2n = {r["sample_id"]: r["num_speakers"] for r in man}
for n in (1, 2, 3, 4, 5):
    parts = []
    for tag, lab in (("sr", "SR"), ("recorr_e7", "e7"), ("recorr_e7s56000", "new")):
        ps = Path(f"runs_local/aishell_ver2pm100_{tag}_per_sample.jsonl")
        if not ps.exists():
            parts.append(f"{lab}=—")
            continue
        rows = [json.loads(l) for l in ps.open() if l.strip()]
        sub = [r for r in rows if id2n.get(r["sample_id"]) == n]
        if not sub:
            parts.append(f"{lab}=—")
            continue
        cer = 100 * sum(r["cp_edits"] for r in sub) / max(1, sum(r["cp_ref_chars"] for r in sub))
        sdrs = [r["si_sdr_db"] for r in sub if r.get("si_sdr_db") is not None]
        sdri = [r["si_sdri_db"] for r in sub if r.get("si_sdri_db") is not None]
        sdr = sum(sdrs) / len(sdrs) if sdrs else float("nan")
        dri = sum(sdri) / len(sdri) if sdri else float("nan")
        parts.append(f"{lab} CER={cer:.1f} SDR={sdr:.2f} SDRi={dri:.2f} n={len(sub)}")
    print(f"  {n}mix: " + " | ".join(parts))

print("\n==== AliMeeting Eval n100 (CER + far-vs-headset SI-SDR) ====")
print(f"{'tag':<28} {'cpCER':>8} {'capped':>8} {'SI-SDR':>8} {'SI-SDRi':>8} {'cnt%':>6}")
for tag, label in (
    ("alimeeting_n100_sr_headset_pad", "SR-CorrNet"),
    ("alimeeting_n100_e7_headset_pad", "Recorr e7 (Aishell-only)"),
    ("alimeeting_n100_recorr_e7s56000", "Recorr e7s56000 (ver2+Ali)"),
):
    m = load(f"runs_local/{tag}_metrics.json")
    c = count_acc(f"runs_local/{tag}_count.jsonl")
    cnt = f"{100*c[0]:.0f}" if c else "—"
    extra = f" meanN={c[1]:.2f} dist={c[2]}" if c else ""
    print(f"{label:<28} {fmt(m,'cp_cer_percent',True):>8} {fmt(m,'cp_cer_capped_ref_percent',True):>8} {fmt(m,'mean_si_sdr_db'):>8} {fmt(m,'mean_si_sdri_db'):>8} {cnt:>6}{extra}")
PY
exit "$fail"
