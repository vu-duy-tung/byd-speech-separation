#!/usr/bin/env bash
# Full 5mix metrics: presence (multi-GPU) + assemble cpCER / SI-SDR / SI-SDRi / Pres Acc.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}
TAG="aishell1mix-5mix-8k-max-test_sr_corrnet_ss_clean_both"
PART_DIR="runs_local/${TAG}_presence_parts"
OUT_PRES="runs_local/${TAG}_presence.jsonl"
OUT_FULL="runs_local/${TAG}_full_metrics.json"
mkdir -p "$PART_DIR" runs_local

echo "[1/2] Presence inference on ${N} GPUs: $GPUS"
pids=()
for i in "${!GPU_ARR[@]}"; do
  gpu="${GPU_ARR[$i]}"
  part="${PART_DIR}/shard${i}.jsonl"
  echo "  launch shard $i on GPU $gpu -> $part"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/eval_mandarin/eval_5mix_presence.py \
    --shard "$i" --num_shards "$N" --device cuda:0 \
    --out_jsonl "$part" &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
if [[ "$fail" -ne 0 ]]; then
  echo "Presence shard failed" >&2
  exit 1
fi

echo "[2/2] Merge presence + assemble metrics -> $OUT_FULL"
"$PY" - <<PY
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.eval_mandarin.score_multispeaker import cpcer_alignment

ROOT = Path('.')
PART_DIR = Path("$PART_DIR")
OUT_PRES = Path("$OUT_PRES")
OUT_FULL = Path("$OUT_FULL")
MANIFEST = Path('data-bin-mandarin/aishell1mix-5mix-8k-max-test/manifests/test.jsonl')
HYP = Path('runs_local/${TAG}_qwen_asr_hyp_guarded.jsonl')
PER = Path('runs_local/${TAG}_per_sample.jsonl')
CKPT = 'sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_clean_both/scratch_weights/best_model.pth'
CFG = 'sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml'

pres = []
for p in sorted(PART_DIR.glob('shard*.jsonl')):
    for line in p.open():
        pres.append(json.loads(line))
pres_by = {r['sample_id']: r for r in pres}
rows = [json.loads(l) for l in MANIFEST.open()]
assert len(pres_by) == len(rows), (len(pres_by), len(rows))

with OUT_PRES.open('w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(pres_by[r['sample_id']], ensure_ascii=False) + '\n')

pres_acc = float(np.mean([pres_by[r['sample_id']]['count_match_all_slots'] for r in rows]))
pres_acc_spk = float(np.mean([pres_by[r['sample_id']]['count_match_spk_slots'] for r in rows]))
slot_acc_all = float(np.mean([pres_by[r['sample_id']]['slot_acc_all'] for r in rows]))
slot_acc_spk = float(np.mean([pres_by[r['sample_id']]['slot_acc_spk'] for r in rows]))
pred_counts = np.array([pres_by[r['sample_id']]['pred_n_spks_spk_slots'] for r in rows])
hist = {str(k): int(v) for k, v in sorted(Counter(pred_counts.tolist()).items())}

hyps = {json.loads(l)['sample_id']: json.loads(l) for l in HYP.open()}
tot_e = tot_r = 0
for row in rows:
    refs = [s['text'] for s in row['sources']]
    hyp_texts = [x.get('text', '') for x in hyps[row['sample_id']]['hypotheses']]
    while len(hyp_texts) < len(refs):
        hyp_texts.append('')
    al = cpcer_alignment(refs, hyp_texts, 8)
    tot_e += al['edits']; tot_r += al['ref_chars']
cp_cer = tot_e / tot_r

sisdrs, sisdris = [], []
for line in PER.open():
    r = json.loads(line)
    sisdrs.append(r['si_sdr_db'])
    sisdris.append(r['si_sdri_db'])
assert len(sisdrs) == len(rows)

summary = {
    'checkpoint': CKPT,
    'config': CFG,
    'dataset': 'aishell1mix-5mix-8k-max-test',
    'num_examples': len(rows),
    'n_spks_gt': 5,
    'presence_threshold': 0.5,
    'cp_cer': cp_cer,
    'cp_cer_percent': 100.0 * cp_cer,
    'cp_edits': tot_e,
    'cp_ref_chars': tot_r,
    'mean_si_sdr_db': float(np.mean(sisdrs)),
    'mean_si_sdri_db': float(np.mean(sisdris)),
    'presence_accuracy': pres_acc,
    'presence_accuracy_percent': 100.0 * pres_acc,
    'presence_accuracy_definition': '(sum(probs>0.5 over all K+2 slots) == n_spks)  [training definition]',
    'presence_accuracy_spk_slots_count_match': pres_acc_spk,
    'presence_slot_accuracy_all': slot_acc_all,
    'presence_slot_accuracy_spk': slot_acc_spk,
    'pred_n_spks_spk_slots_hist': hist,
    'mean_pred_n_spks_spk_slots': float(pred_counts.mean()),
    'artifacts': {
        'presence_jsonl': str(OUT_PRES),
        'per_sample': str(PER),
        'hyp_guarded': str(HYP),
    },
}
OUT_FULL.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print(f'Wrote {OUT_FULL}')
PY
