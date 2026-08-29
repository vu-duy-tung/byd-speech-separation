#!/usr/bin/env python3
"""Export RecorrNet listening demos from Aishell1Mix test (exact-N, cpCER=0).

Ranks full-test per-sample metrics, re-infers the chosen clips, and writes
PIT-aligned estimates next to refs under ``demo/recorrnet/{N}mix/{id}/``.
Does not rank/drop streams by energy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def si_sdr(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    estimate = estimate.astype(np.float64)
    target = target.astype(np.float64)
    estimate = estimate - np.mean(estimate)
    target = target - np.mean(target)
    target_energy = np.sum(target**2) + eps
    projection = np.sum(estimate * target) * target / target_energy
    noise = estimate - projection
    return float(10.0 * np.log10((np.sum(projection**2) + eps) / (np.sum(noise**2) + eps)))


def match_length(arrays: List[np.ndarray]) -> List[np.ndarray]:
    n = min(len(a) for a in arrays)
    return [np.asarray(a[:n], dtype=np.float32) for a in arrays]


def pit_align(ests: List[np.ndarray], refs: List[np.ndarray]) -> Tuple[List[np.ndarray], List[int], float]:
    ests, refs = match_length(ests), match_length(refs)
    n = len(refs)
    best_score = -float("inf")
    best_perm: Tuple[int, ...] = tuple(range(n))
    for perm in itertools.permutations(range(n)):
        score = float(np.mean([si_sdr(ests[i], refs[perm[i]]) for i in range(n)]))
        if score > best_score:
            best_score = score
            best_perm = perm
    aligned = [None] * n
    for i, ref_idx in enumerate(best_perm):
        aligned[ref_idx] = ests[i]
    return [np.asarray(a, dtype=np.float32) for a in aligned], list(best_perm), best_score


def load_mono(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def separate_one(model: Any, mix: np.ndarray) -> List[np.ndarray]:
    mix_t = torch.from_numpy(np.asarray(mix, dtype=np.float32))
    mix_std = float(mix_t.std().item()) + 1e-8
    result = model.process_waveform(mix_t)
    estimates = []
    for wav in result.get("waveforms") or []:
        arr = wav.detach().float().cpu().numpy().reshape(-1)
        estimates.append(np.asarray(arr * mix_std, dtype=np.float32))
    n = len(mix)
    out = []
    for est in estimates:
        if len(est) > n:
            est = est[:n]
        elif len(est) < n:
            est = np.pad(est, (0, n - len(est)))
        out.append(est)
    return out


def pick_top(
    metrics: List[Dict[str, Any]],
    latency: Dict[str, Dict[str, Any]],
    n_spk: int,
    k: int,
    min_dur: float,
) -> List[Dict[str, Any]]:
    cand = []
    for row in metrics:
        sid = str(row["sample_id"])
        lat = latency.get(sid, {})
        pred = lat.get("pred_n_spks")
        if pred is not None and int(pred) != n_spk:
            continue
        if int(row.get("num_speakers", n_spk)) != n_spk:
            continue
        if float(row.get("cp_cer", 1.0)) != 0.0:
            continue
        dur = float(row.get("media_s") or 0.0)
        if dur < min_dur:
            continue
        cand.append(row)
    cand.sort(key=lambda r: float(r["si_sdri_db"]), reverse=True)
    return cand[:k]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--min_dur", type=float, default=3.5)
    p.add_argument(
        "--out_dir",
        type=Path,
        default=REPO_ROOT / "demo" / "recorrnet",
    )
    args = p.parse_args()

    cfg = REPO_ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_v2.yaml"
    ckpt = REPO_ROOT / "exp_local/eval_snapshots/recorr_v2_e7s4000/model.pt"

    from sr_corrnet import SSInference

    model = SSInference.from_pretrained(config=str(cfg), checkpoint_path=str(ckpt), device=args.device)

    index: Dict[str, Any] = {
        "model": "recorr_v2_e7s4000",
        "config": str(cfg),
        "checkpoint": str(ckpt),
        "selection": "exact speaker count, cpCER=0, duration>=min_dur, highest SI-SDRi",
        "mixes": {},
    }

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for n in (2, 3, 4, 5):
        ds = f"aishell1mix-{n}mix-8k-max-test"
        metrics = read_jsonl(REPO_ROOT / "runs_local" / f"{ds}_recorr_v2_e7s4000_full_per_sample.jsonl")
        latency = {
            str(r["sample_id"]): r
            for r in read_jsonl(REPO_ROOT / "runs_local" / f"{ds}_recorr_v2_e7s4000_full_sep_latency.jsonl")
        }
        man = {
            str(r["sample_id"]): r
            for r in read_jsonl(REPO_ROOT / "data-bin-mandarin" / ds / "manifests" / "test.jsonl")
        }
        top = pick_top(metrics, latency, n, args.top_k, args.min_dur)
        mix_entries = []
        for rank, row in enumerate(top, start=1):
            sid = str(row["sample_id"])
            m = man[sid]
            mix, sr = load_mono(Path(m["mix_path"]))
            if sr != 8000:
                raise ValueError(f"{sid}: expected 8 kHz, got {sr}")
            refs = [load_mono(Path(src["audio_path"]))[0] for src in m["sources"]]
            ests = separate_one(model, mix)
            if len(ests) != n:
                raise RuntimeError(f"{sid}: predicted {len(ests)} streams, expected {n}")
            aligned, perm, sisdr = pit_align(ests, refs)
            mix_aligned = match_length([mix] + refs + aligned)
            mix_a = mix_aligned[0]
            refs_a = mix_aligned[1 : 1 + n]
            ests_a = mix_aligned[1 + n :]
            mix_scores = [si_sdr(mix_a, r) for r in refs_a]
            sisdri = sisdr - float(np.mean(mix_scores))

            dest = args.out_dir / f"{n}mix" / sid
            dest.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest / "mix.wav"), mix_a, sr)
            for k, (ref, est) in enumerate(zip(refs_a, ests_a), start=1):
                sf.write(str(dest / f"s{k}_ref.wav"), ref, sr)
                sf.write(str(dest / f"s{k}.wav"), est, sr)

            meta = {
                "sample_id": sid,
                "n_mix": n,
                "rank": rank,
                "duration_s": round(len(mix_a) / sr, 3),
                "cp_cer": float(row["cp_cer"]),
                "si_sdr_db": round(sisdr, 3),
                "si_sdri_db": round(sisdri, 3),
                "si_sdri_db_full_eval": round(float(row["si_sdri_db"]), 3),
                "best_perm_est_to_ref": perm,
                "texts": [src.get("text") for src in m["sources"]],
                "speakers": [src.get("speaker") for src in m["sources"]],
                "checkpoint": "recorr_v2_e7s4000",
            }
            (dest / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            mix_entries.append(meta)
            print(f"{n}mix rank{rank} {sid} SI-SDRi={sisdri:.2f} dB")
        index["mixes"][f"{n}mix"] = mix_entries

    (args.out_dir / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir), "n_clips": sum(len(v) for v in index["mixes"].values())}, indent=2))


if __name__ == "__main__":
    main()
