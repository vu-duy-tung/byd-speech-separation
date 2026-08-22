#!/usr/bin/env python3
"""Run SR-CorrNet on a few 1–5mix test clips and write listening demos.

Layout:
  demo/{N}mix/{utt_id}/
    mix.wav          # original mixture (native 16 kHz)
    s1.wav ... sN.wav  # extracted streams (resampled back to 16 kHz)
    meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_3spk.yaml"
CKPT = (
    REPO_ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_3spk/"
    "scratch_weights/best_model.pth"
)
SCP_ROOT = REPO_ROOT / "data/scp/scp_aishell1mix"
OUT_ROOT = REPO_ROOT / "demo"
N_PER_MIX = 2  # a few samples per condition


def parse_scp(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            key, wav = line.split()
            rows.append((key, wav))
    return rows


def fit_length(wav: np.ndarray, length: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) == length:
        return wav
    if len(wav) > length:
        return wav[:length]
    return np.pad(wav, (0, length - len(wav)))


def select_top_energy(estimates, num_speakers: int):
    if len(estimates) == num_speakers:
        return estimates
    if len(estimates) < num_speakers:
        length = max((len(e) for e in estimates), default=0)
        out = list(estimates)
        while len(out) < num_speakers:
            out.append(np.full(length, 1e-8, dtype=np.float32))
        return out
    energies = [float(np.mean(np.square(e))) for e in estimates]
    order = sorted(range(len(estimates)), key=lambda i: energies[i], reverse=True)
    return [estimates[i] for i in order[:num_speakers]]


def main() -> None:
    from sr_corrnet import SSInference

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device}")
    model = SSInference.from_pretrained(
        config=str(CONFIG),
        checkpoint_path=str(CKPT),
        device=device,
    )
    model_fs = int(model.engine.fs)  # 8000
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    index = []
    for n_spks in range(1, 6):
        scp = SCP_ROOT / f"{n_spks}mix" / "tt_mix.scp"
        rows = parse_scp(scp)[:N_PER_MIX]
        for key, mix_path in rows:
            # original mix at native rate (16 kHz)
            mix_orig, sr_orig = librosa.load(mix_path, sr=None, mono=True)
            mix_orig = np.asarray(mix_orig, dtype=np.float32)

            # model input at 8 kHz
            mix_8k = librosa.resample(mix_orig, orig_sr=sr_orig, target_sr=model_fs)
            mix_t = torch.from_numpy(mix_8k)
            mix_std = float(mix_t.std().item()) + 1e-8

            with torch.inference_mode():
                result = model.process_waveform(mix_t)
            waves = result.get("waveforms") or []
            estimates_8k = []
            for w in waves:
                arr = w.detach().float().cpu().numpy().reshape(-1) * mix_std
                estimates_8k.append(np.asarray(arr, dtype=np.float32))
            estimates_8k = [fit_length(e, len(mix_8k)) for e in estimates_8k]

            # resample estimates back to original mix rate for listening
            estimates = [
                librosa.resample(e, orig_sr=model_fs, target_sr=sr_orig)
                for e in estimates_8k
            ]
            estimates = [fit_length(e, len(mix_orig)) for e in estimates]

            out_dir = OUT_ROOT / f"{n_spks}mix" / key
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(out_dir / "mix.wav", mix_orig, sr_orig)
            for i, est in enumerate(estimates, start=1):
                sf.write(out_dir / f"s{i}.wav", est, sr_orig)

            meta = {
                "utt_id": key,
                "n_spks_gt": n_spks,
                "n_estimates": len(estimates),
                "n_spks_mode": "unknown",
                "mix_path": mix_path,
                "sample_rate_hz": int(sr_orig),
                "model_fs_hz": model_fs,
                "checkpoint": str(CKPT),
            }
            with (out_dir / "meta.json").open("w") as f:
                json.dump(meta, f, indent=2)
            index.append(meta)
            print(f"[{n_spks}mix] {key} -> {out_dir}  ({len(estimates)} streams @ {sr_orig} Hz)")

    with (OUT_ROOT / "index.json").open("w") as f:
        json.dump(index, f, indent=2)

    readme = OUT_ROOT / "README.md"
    readme.write_text(
        "# Qualitative separation demos (Aishell1Mix 1–5)\n\n"
        "Checkpoint: `1ch_aishell1mix_var_2_3spk` / `best_model.pth` "
        "(variable-speaker AttractorSplit).\n\n"
        "Each sample folder contains:\n"
        "- `mix.wav` — original mixture (16 kHz)\n"
        "- `s1.wav` … `sN.wav` — extracted streams (inference at 8 kHz, "
        "resampled back to 16 kHz)\n"
        "- `meta.json` — paths and settings\n\n"
        f"{N_PER_MIX} samples per `{{1..5}}mix` condition.\n"
        "Speaker count is inferred by the attractor presence head (`n_spks=None`).\n"
    )
    print(f"Wrote {OUT_ROOT} ({len(index)} samples)")


if __name__ == "__main__":
    main()
