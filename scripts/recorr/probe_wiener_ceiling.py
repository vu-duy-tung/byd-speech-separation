#!/usr/bin/env python3
"""Ceiling probe: how much can an explicit mixture-source correlation buy?

For each test clip we build the multi-frame neighborhood x̃ (same 3x3 patch,
L=9 taps as the model) and compare, per source:

  mix      SI-SNR of the mixture itself (input)
  sr       SR-CorrNet clean_both forward (oracle N, PIT)
  mf       oracle matched filter  w ∝ r̄_xs      (no R^-1 -> tests whether the
           raw correlation is a useful filter direction at all)
  wf(K)    closed-form Wiener     w = (R̄_xx+λI)^-1 r̄_xs, statistics smoothed
           over ±K frames (K=0 is instantaneous rank-1)
  wf(K,c)  same, but r̄_xs degraded to cosine similarity c against the oracle
           (emulates an imperfect learned r_xs head)

All statistics are measured from the STFT only (plus oracle S for r_xs), no
network. This ranks design options before we train anything:
  - if wf(K=big, c=1) >> sr: the closed-form branch has real headroom
  - wf at c=0.3..0.5 shows how good a learned head must be before it helps
  - mf vs wf shows how much of the value is the R^-1 whitening
"""
from __future__ import annotations

import copy
import os
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")

from sr_corrnet.models.SR_CorrNet_SS.dataset import MyDataset, _collate
from sr_corrnet.models.SR_CorrNet_SS.model import Model
from sr_corrnet.utils import util_stft, util_system
from sr_corrnet.utils.util_engine import (
    _fix_compiled_state_dict,
    _migrate_state_dict,
    filter_compatible_state_dict,
)

EPS = 1.0e-8


def si_snr(est: torch.Tensor, ref: torch.Tensor) -> float:
    est = est.flatten().float()
    ref = ref.flatten().float()
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    noise = est - proj
    return float(10.0 * torch.log10(proj.pow(2).sum() / (noise.pow(2).sum() + EPS) + EPS))


def smooth_time(x: torch.Tensor, half: int) -> torch.Tensor:
    """Centered box average over the last (time) axis. half=0 -> identity."""
    if half <= 0:
        return x
    T = x.shape[-1]
    csum = torch.cat(
        [torch.zeros_like(x[..., :1]), x.cumsum(dim=-1)], dim=-1
    )  # ..., T+1
    idx_hi = torch.clamp(torch.arange(T, device=x.device) + half + 1, max=T)
    idx_lo = torch.clamp(torch.arange(T, device=x.device) - half, min=0)
    out = (csum[..., idx_hi] - csum[..., idx_lo]) / (idx_hi - idx_lo).to(x.real.dtype)
    return out


def degrade_to_cos(r: torch.Tensor, c: float, gen: torch.Generator) -> torch.Tensor:
    """Mix r with white noise so E[cos(r̃, r)] ≈ c per L-vector (dim 0)."""
    if c >= 0.999:
        return r
    noise = torch.complex(
        torch.randn(r.real.shape, generator=gen, device=r.device),
        torch.randn(r.real.shape, generator=gen, device=r.device),
    )
    r_norm = r.abs().pow(2).sum(dim=0, keepdim=True).sqrt() + EPS
    n_norm = noise.abs().pow(2).sum(dim=0, keepdim=True).sqrt() + EPS
    noise = noise / n_norm * r_norm
    s = (1.0 - c * c) ** 0.5
    return c * r + s * noise


def wiener_estimate(x_mf: torch.Tensor, s: torch.Tensor, half: int,
                    load: float, cos_c: float, gen: torch.Generator,
                    matched_only: bool = False) -> torch.Tensor:
    """x_mf: (L, F, T) complex neighborhood; s: (F, T) oracle source STFT.

    Returns Ŷ (F, T): x̃ᵀ w with w = (R̄+λI)^-1 r̄ per TF bin.
    ŷ = x̃ᵀw is optimal for w = solve(E[x̃* x̃ᵀ], E[x̃* S]).
    """
    L, F, T = x_mf.shape
    xc = x_mf.conj()
    # instantaneous statistics, then temporal expectation
    r_inst = xc * s.unsqueeze(0)                              # L, F, T
    R_inst = xc.unsqueeze(1) * x_mf.unsqueeze(0)              # L, L, F, T
    r = smooth_time(r_inst, half)
    R = smooth_time(R_inst, half)
    if cos_c < 0.999:
        r = degrade_to_cos(r, cos_c, gen)
    if matched_only:
        # w ∝ r*: correlation used directly as filter direction, with an
        # oracle per-frequency complex scale (generous to the matched filter).
        y_dir = torch.einsum("lft,lft->ft", x_mf, r.conj())
        num = (y_dir.conj() * s).sum(dim=-1, keepdim=True)
        den = y_dir.abs().pow(2).sum(dim=-1, keepdim=True) + EPS
        return y_dir * (num / den)
    tr = torch.einsum("llft->ft", R).real / L                 # mean eigenvalue
    eye = torch.eye(L, device=x_mf.device, dtype=x_mf.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w = torch.linalg.solve(R_l, r.permute(1, 2, 0).unsqueeze(-1)).squeeze(-1)  # F,T,L
    return torch.einsum("lft,ftl->ft", x_mf, w)


def load_sr_model(device: str):
    yaml_path = ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml"
    full = util_system.parse_yaml(str(yaml_path))["config"]
    model = Model(**copy.deepcopy(full["model"])).to(device)
    ckpt = ROOT / "sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt"
    raw = torch.load(str(ckpt), map_location=device, weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    sd = _migrate_state_dict(_fix_compiled_state_dict(sd))
    sd, _ = filter_compatible_state_dict(model, sd)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, full


def sr_forward_sisnr(model, istft, model_input, target_src, n_spks, device):
    with torch.inference_mode():
        out, _, _ = model(model_input, n_spks=n_spks)
    est = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out]
    n = len(target_src)
    best = None
    for perm in permutations(range(len(est)), n):
        val = sum(si_snr(est[perm[k]], target_src[k]) for k in range(n)) / n
        best = val if best is None else max(best, val)
    return best


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:5"
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    torch.manual_seed(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(0)

    model, full = load_sr_model(device)
    stft = util_stft.STFT(**full["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=device, normalize=True)

    configs = [
        ("mf  oracle-r matched (K=12)", dict(half=12, load=0.05, cos=1.0, matched=True)),
        ("wf  K=0   c=1.0 (inst rank-1)", dict(half=0, load=0.05, cos=1.0, matched=False)),
        ("wf  K=4   c=1.0", dict(half=4, load=0.05, cos=1.0, matched=False)),
        ("wf  K=12  c=1.0", dict(half=12, load=0.05, cos=1.0, matched=False)),
        ("wf  K=40  c=1.0", dict(half=40, load=0.05, cos=1.0, matched=False)),
        ("wf  K=12  c=0.7", dict(half=12, load=0.05, cos=0.7, matched=False)),
        ("wf  K=12  c=0.5", dict(half=12, load=0.05, cos=0.5, matched=False)),
        ("wf  K=12  c=0.3", dict(half=12, load=0.05, cos=0.3, matched=False)),
    ]

    scores = defaultdict(lambda: defaultdict(list))
    scp_dir = full["dataset"]["scp_dir"]
    for mixname in ("2mix_clean", "3mix_clean", "5mix_clean"):
        d_dir = full["dataset"][mixname]["test"]
        ds = MyDataset(
            full["dataset"], partition="test",
            wave_scp_srcs=[os.path.join(scp_dir, mixname, s) for s in d_dir["spk"]],
            wave_scp_srcs_reverb=None,
            wave_scp_mix=os.path.join(scp_dir, mixname, d_dir["mixture"]),
            wave_scp_noise=None, dynamic_mixing=False,
        )
        for i in range(n_clips):
            batch = _collate([ds[i]])
            mix = batch["mixture"]
            mix_b = mix.unsqueeze(1) if mix.dim() == 2 else mix.permute(0, 2, 1)
            mix_b = (mix_b / mix_b.std(dim=-1, keepdim=True).clamp_min(1e-6)).to(device)
            X = stft(mix_b, cplx=True)                       # 1, M, F, T
            targets = [t.to(device) / mix.std(dim=-1, keepdim=True).clamp_min(1e-6).to(device)
                       for t in batch["target"]]
            S = [stft(t, cplx=True) for t in targets]        # each 1, F, T
            t_src = [istft(s_, cplx=True) for s_ in S]
            model_input = torch.cat([X.real, X.imag], dim=1)
            n_spks = batch["n_spks"].to(device)

            x_mf = model._multiframe(X, model.L_p, model.L_f, model.L_h, model.L_l)
            x_mf = x_mf[0, 0].permute(1, 0, 2) if x_mf.dim() == 4 else x_mf[0].squeeze(0)
            # x_mf from model: B, M, L, F, T -> (L, F, T)

            scores[mixname]["mix (input)"].append(
                sum(si_snr(istft(X[:, 0], cplx=True), t) for t in t_src) / len(t_src))
            scores[mixname]["sr  clean_both (oracle N)"].append(
                sr_forward_sisnr(model, istft, model_input, t_src, n_spks, device))
            for name, cfg in configs:
                vals = []
                for k, s_k in enumerate(S):
                    y = wiener_estimate(
                        x_mf, s_k[0], cfg["half"], cfg["load"], cfg["cos"], gen,
                        matched_only=cfg["matched"])
                    vals.append(si_snr(istft(y.unsqueeze(0), cplx=True), t_src[k]))
                scores[mixname][name].append(sum(vals) / len(vals))

    for mixname, rows in scores.items():
        print(f"\n=== {mixname} (n={n_clips}, mean SI-SNR dB) ===")
        for name, vals in rows.items():
            print(f"  {name:34s} {sum(vals)/len(vals):8.2f}")


if __name__ == "__main__":
    main()
