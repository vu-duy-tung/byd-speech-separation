#!/usr/bin/env python3
"""Compute presence accuracy on Aishell1Mix 5mix test; assemble full metrics.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_mandarin/eval_5mix_presence.py --shard 0 --num_shards 4
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_mandarin/run_5mix_full_metrics.sh
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data-bin-mandarin/aishell1mix-5mix-8k-max-test/manifests/test.jsonl"
DEFAULT_CKPT = (
    ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_clean_both"
    / "scratch_weights/best_model.pth"
)
DEFAULT_CFG = (
    ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml"
)
MAX_N = 5
THRES = 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--out_jsonl", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.manifest.open()]
    rows = rows[args.shard :: args.num_shards]
    if args.limit is not None:
        rows = rows[: args.limit]

    from sr_corrnet import SSInference

    print(f"[shard {args.shard}/{args.num_shards}] n={len(rows)} device={args.device}")
    inf = SSInference.from_pretrained(
        config=str(args.config), checkpoint_path=str(args.checkpoint), device=args.device
    )
    model = inf.engine.model
    stft = inf.engine.stft
    device = inf.engine.device

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    gt = np.array([0] + [1] * MAX_N + [0], dtype=np.float32)

    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for row in tqdm(rows, desc=f"presence shard{args.shard}"):
            sid = row["sample_id"]
            wav, sr = sf.read(row["mix_path"], dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            if int(sr) != 8000:
                raise ValueError(f"{sid}: expected 8kHz, got {sr}")
            mix = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(device)
            mix = mix / (mix.std() + 1e-8)
            if mix.ndim == 1:
                mix = mix.unsqueeze(0)
            with torch.inference_mode():
                mixture_stft = stft(mix, cplx=True)
                model_input = torch.cat(
                    [torch.real(mixture_stft), torch.imag(mixture_stft)], dim=0
                )
                _, _, pres = model(model_input, aux_loss=False, n_spks=None)
                probs = pres["probs"][0].detach().float().cpu().numpy()
            pred_bin = (probs > THRES).astype(np.float32)
            estim_num_all = int(pred_bin.sum())
            estim_num_spk = int(pred_bin[1 : 1 + MAX_N].sum())
            rec = {
                "sample_id": sid,
                "presence_probs": probs.tolist(),
                "gt_presence": gt.tolist(),
                "pred_n_spks_all_slots": estim_num_all,
                "pred_n_spks_spk_slots": estim_num_spk,
                "count_match_all_slots": estim_num_all == MAX_N,
                "count_match_spk_slots": estim_num_spk == MAX_N,
                "slot_acc_all": float((pred_bin == gt).mean()),
                "slot_acc_spk": float((pred_bin[1 : 1 + MAX_N] == gt[1 : 1 + MAX_N]).mean()),
                "active_spk_slots": [i for i in range(1, MAX_N + 1) if probs[i] > THRES],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[shard {args.shard}] wrote {args.out_jsonl}")


if __name__ == "__main__":
    main()
