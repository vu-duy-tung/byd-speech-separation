#!/usr/bin/env python3
"""Smoke test: BA checkpoints must keep audible speaker energy (not bg-steal collapse).

Checks speaker_rms / mix_rms on fixed noisy demos. Fails on the known collapsed
mode (speakers ~1e-8, bg carries the mix) without waiting for mid-epoch valid.

Examples:
  # Expect FAIL on collapsed mid-ckpt, PASS on English WSJ remapped init
  .venv/bin/python scripts/analyze_filters/smoke_ba_no_collapse.py \\
      --ckpt sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_ba/scratch_weights/best_model.pth

  .venv/bin/python scripts/analyze_filters/smoke_ba_no_collapse.py --ckpt wsj

  # After a few train steps (optional quick train not included — use engine probe)
  .venv/bin/python scripts/analyze_filters/smoke_ba_no_collapse.py --ckpt home
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import soundfile as sf
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _load_state(path: str, model):
    from sr_corrnet.utils import util_engine

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
            meta = {k: ckpt[k] for k in ("epoch", "step") if k in ckpt}
        elif "model" in ckpt:
            sd = ckpt["model"]
            meta = {}
        else:
            sd = ckpt
            meta = {}
    else:
        sd, meta = ckpt, {}
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    # Expand WSJ query bank if needed
    if "spk_split.spk_query" in sd and sd["spk_split.spk_query"].shape[1] == 7:
        sd = util_engine._expand_spk_query_for_bg(sd, model)
    miss, unexp = model.load_state_dict(sd, strict=False)
    return meta, miss, unexp


def _rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


def eval_clip(model, stft, istft, mix_path: str, n_spks: int, device):
    wav, sr = sf.read(mix_path)
    wav = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    if wav.dim() > 1:
        wav = wav[:, 0]
    wav = wav.unsqueeze(0)
    mix_std = wav.std().clamp(min=1e-8)
    X = stft((wav / mix_std).to(device), cplx=True)
    if X.dim() == 3:
        X = X.unsqueeze(1)
    inp = torch.cat([torch.real(X), torch.imag(X)], dim=1)
    with torch.no_grad():
        est, _, pres = model(inp, aux_loss=False, n_spks=None)

    def to_wav(lst):
        e = torch.complex(lst[0][..., 0], lst[0][..., 1])
        return istft(e.squeeze(1), cplx=True) * mix_std.to(device)

    mix_r = _rms(wav)
    spk_rs = [_rms(to_wav([e]).cpu()) for e in est]
    bg_r = 0.0
    if pres is not None and pres.get("split_bg") is not None:
        bg_r = _rms(to_wav(pres["split_bg"]).cpu())
    return mix_r, spk_rs, bg_r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--ckpt",
        default="wsj",
        help="Path to .pth/.pt, or 'wsj' / 'home' shortcuts",
    )
    ap.add_argument("--min-spk-rel-rms", type=float, default=0.02,
                    help="Fail if mean speaker_rms/mix_rms < this (default 0.02)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--config", default="1ch_aishell1mix_var_2_5spk_ba.yaml")
    args = ap.parse_args()

    from sr_corrnet.utils import util_system, util_stft
    from sr_corrnet.models.SR_CorrNet_SS.model import Model

    cfg_path = os.path.join(
        REPO, "sr_corrnet", "models", "SR_CorrNet_SS", "configs", args.config)
    cfg = util_system.parse_yaml(cfg_path)["config"]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = Model(**cfg["model"]).to(device).eval()

    if args.ckpt == "wsj":
        ckpt_path = os.path.join(REPO, "sr_corrnet/checkpoints/SS/1ch_WSJ_var_2_5spk/model.pt")
    elif args.ckpt == "home":
        ckpt_path = os.path.join(
            REPO, "sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_ba/model.pt")
    else:
        ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(REPO, args.ckpt)

    if not os.path.isfile(ckpt_path):
        print(f"FAIL: checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 2

    meta, miss, unexp = _load_state(ckpt_path, model)
    print(f"ckpt={ckpt_path}")
    print(f"meta={meta} miss={len(miss)} unexp={len(unexp)}")

    stft = util_stft.STFT(**cfg["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**cfg["stft"], device=device, normalize=True)

    clips = []
    for pattern, n in [
        ("demo/ba_corrnet_noise/1mix_noise/*/mix.wav", 1),
        ("demo/ba_corrnet_noise/2mix_noise/*/mix.wav", 2),
    ]:
        for p in sorted(glob.glob(os.path.join(REPO, pattern)))[:2]:
            clips.append((p, n))

    if not clips:
        print("FAIL: no demo mixes found under demo/ba_corrnet_noise/", file=sys.stderr)
        return 2

    ok = True
    rels = []
    for path, n in clips:
        mix_r, spk_rs, bg_r = eval_clip(model, stft, istft, path, n, device)
        mean_spk = float(np.mean(spk_rs)) if spk_rs else 0.0
        rel = mean_spk / max(mix_r, 1e-8)
        rels.append(rel)
        tag = "OK" if rel >= args.min_spk_rel_rms else "COLLAPSE"
        if tag != "OK":
            ok = False
        print(
            f"  [{tag}] {os.path.relpath(path, REPO)} n={n} "
            f"mix={mix_r:.3e} spk={mean_spk:.3e} bg={bg_r:.3e} spk/mix={rel:.3e}"
        )

    mean_rel = float(np.mean(rels))
    print(f"mean spk/mix_rms={mean_rel:.3e}  threshold={args.min_spk_rel_rms:g}")
    if ok:
        print("PASS: speaker amplitude looks healthy")
        return 0
    print("FAIL: speaker amplitude collapse (bg-steal / silent speech)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
