#!/usr/bin/env python3
"""Presence accuracy on Aishell1Mix {N}mix clean test (supports BA +3 queries).

Training-style count accuracy uses speaker slots only:
  (sum(probs[1:1+max_n_spks] > 0.5) == n_spks).

BA GT vector: [start=0, active…, pad…, residual=1, end=0].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]


def _gt_presence(n_spks: int, max_n_spks: int, use_bg: bool) -> np.ndarray:
    if use_bg:
        return np.asarray(
            [0] + [1] * n_spks + [0] * (max_n_spks - n_spks) + [1, 0],
            dtype=np.float32,
        )
    return np.asarray(
        [0] + [1] * n_spks + [0] * (max_n_spks - n_spks + 1),
        dtype=np.float32,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out_jsonl", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())["config"]
    max_n = int(cfg.get("max_n_spks", 5))
    use_bg = bool(
        cfg.get("use_bg_attractor", False)
        or cfg.get("dataset", {}).get("use_bg_attractor", False)
        or cfg.get("model", {})
        .get("spk_split", {})
        .get("varying", {})
        .get("use_bg_attractor", False)
    )

    rows = [json.loads(l) for l in args.manifest.open()]
    rows = rows[args.shard :: args.num_shards]
    if args.limit is not None:
        rows = rows[: args.limit]

    from sr_corrnet import SSInference

    print(
        f"[shard {args.shard}/{args.num_shards}] n={len(rows)} "
        f"max_n={max_n} use_bg={use_bg} device={args.device}"
    )
    inf = SSInference.from_pretrained(
        config=str(args.config),
        checkpoint_path=str(args.checkpoint),
        device=args.device,
    )
    model = inf.engine.model
    stft = inf.engine.stft
    device = inf.engine.device

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for row in tqdm(rows, desc=f"presence shard{args.shard}"):
            sid = row["sample_id"]
            n_spks = int(row.get("num_speakers") or len(row["sources"]))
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

            gt = _gt_presence(n_spks, max_n, use_bg)
            if probs.shape[0] != gt.shape[0]:
                raise RuntimeError(
                    f"{sid}: probs len {probs.shape[0]} != gt {gt.shape[0]} "
                    f"(use_bg={use_bg}, max_n={max_n})"
                )
            pred_bin = (probs > args.threshold).astype(np.float32)
            estim_num_all = int(pred_bin.sum())
            estim_num_spk = int(pred_bin[1 : 1 + max_n].sum())
            # Training definition in engine.calculate_loss
            count_match_train = estim_num_spk == n_spks
            rec = {
                "sample_id": sid,
                "n_spks_gt": n_spks,
                "presence_probs": probs.tolist(),
                "gt_presence": gt.tolist(),
                "pred_n_spks_all_slots": estim_num_all,
                "pred_n_spks_spk_slots": estim_num_spk,
                "count_match_all_slots": estim_num_all == n_spks,
                "count_match_spk_slots": count_match_train,
                "presence_accuracy": count_match_train,
                "slot_acc_all": float((pred_bin == gt).mean()),
                "slot_acc_spk": float(
                    (pred_bin[1 : 1 + max_n] == gt[1 : 1 + max_n]).mean()
                ),
                "active_spk_slots": [
                    i for i in range(1, max_n + 1) if probs[i] > args.threshold
                ],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[shard {args.shard}] wrote {args.out_jsonl}")


if __name__ == "__main__":
    main()
