#!/usr/bin/env python3
"""Does RecorrNet's r_xs actually make a better *filter*?

SI-SNR of Ŷ is polarity-invariant, so cosine(r, r*) ≈ −1 cannot prove audio
quality. This probe applies the *same* linear map to each r:

    w = (R̄ + λI)^{-1} r,   Ŷ = wᵀ x̃

R̄ is the mixture autocorrelation (identical for every method). Only r
changes: oracle r*, Recorr r̂, Recorr r(Ŷ), SR r(Ŷ), mixture r(X).
Flipping r flips Ŷ and SI-SNR is unchanged, so this comparison is about
whether r is a useful Wiener observation, not about sign.

Also: RecorrNet deep filter with r̂ vs with r̂ = 0 (h and R still present).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")

from sr_corrnet.models.SR_CorrNet_SS.dataset import MyDataset, _collate
from sr_corrnet.models.SR_CorrNet_SS.loss import _pit_corr_perm
from sr_corrnet.models.SR_CorrNet_SS.model import Model
from sr_corrnet.models.SR_CorrNet_SS.modules.module import smooth_time_box
from sr_corrnet.utils import util_stft, util_system
from sr_corrnet.utils.util_engine import (
    _fix_compiled_state_dict,
    _migrate_state_dict,
    filter_compatible_state_dict,
)

EPS = 1.0e-8
LOAD = 0.05
MIXES = ("2mix_clean", "3mix_clean", "4mix_clean", "5mix_clean")


def si_snr(est, ref):
    est = est.flatten().float() - est.flatten().float().mean()
    ref = ref.flatten().float() - ref.flatten().float().mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    noise = est - proj
    return float(10.0 * torch.log10(proj.pow(2).sum() / (noise.pow(2).sum() + EPS) + EPS))


def pit_sisnr(est_wavs, tgt_wavs):
    n = len(tgt_wavs)
    best = None
    for perm in permutations(range(len(est_wavs)), n):
        val = sum(si_snr(est_wavs[perm[k]], tgt_wavs[k]) for k in range(n)) / n
        best = val if best is None else max(best, val)
    return best


def load_model(yaml_name, ckpt_stem, device):
    full = util_system.parse_yaml(
        str(ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs" / yaml_name)
    )["config"]
    model = Model(**copy.deepcopy(full["model"])).to(device)
    ckpt = ROOT / f"sr_corrnet/checkpoints/SS/{ckpt_stem}/model.pt"
    raw = torch.load(str(ckpt), map_location=device, weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    sd = _migrate_state_dict(_fix_compiled_state_dict(sd))
    sd, _ = filter_compatible_state_dict(model, sd)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, full


def flat_to_r_unnorm(z_flat, scale):
    """B,N,T,F,2ML  (r/s) → list of N tensors ML,F,T unnormalized."""
    B, N, T, F, two = z_flat.shape
    ml = two // 2
    r = torch.view_as_complex(z_flat.reshape(B, N, T, F, ml, 2).contiguous())
    r = r.permute(0, 1, 4, 3, 2) * scale.reshape(B, 1, 1, F, T)
    return [r[0, k] for k in range(N)]


def mixture_R(xv, half):
    """xv B,ML,F,T → R ML,ML,F,T and tr F,T for batch 0."""
    x = xv[0]
    R = torch.einsum("ift,jft->ijft", x.conj(), x)
    R = smooth_time_box(R, half)
    L = x.shape[0]
    tr = torch.einsum("llft->ft", R).real / L
    return R, tr


def wiener_y(xv, r_mlft, R, tr, load):
    L = r_mlft.shape[0]
    eye = torch.eye(L, device=xv.device, dtype=xv.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w = torch.linalg.solve(R_l, r_mlft.permute(1, 2, 0).unsqueeze(-1)).squeeze(-1)
    w = torch.view_as_complex(torch.nan_to_num(torch.view_as_real(w)))
    y = torch.einsum("lft,ftl->ft", xv[0], w)
    return torch.view_as_complex(torch.nan_to_num(torch.view_as_real(y)))


def wavs_from_y(ys, istft):
    return [istft(y.unsqueeze(0), cplx=True) for y in ys]


def inter_spk_mag_cos(z_flat):
    """Mean cosine of |r| tap vectors across speaker pairs. z: 1,N,T,F,2ML."""
    mag = z_flat.reshape(*z_flat.shape[:-1], 9, 2).norm(dim=-1)[0]
    N = mag.shape[0]
    if N < 2:
        return float("nan")
    mag = mag.flatten(1)
    mag = mag / mag.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    vals = []
    for i in range(N):
        for j in range(i + 1, N):
            vals.append(float((mag[i] * mag[j]).sum()))
    return sum(vals) / len(vals)


def pick_indices(n, k, seed):
    rng = np.random.RandomState(seed)
    k = min(k, n)
    return np.sort(rng.choice(n, size=k, replace=False)).tolist()


@torch.no_grad()
def recorr_zero_r(model, x, n_spks):
    saved_plug = model.recorr_plugin_from_est
    orig = model._predict_rxs

    def zeros(head, h, z_xx):
        return orig(head, h, z_xx) * 0

    model.recorr_plugin_from_est = False
    model._predict_rxs = zeros
    try:
        out, _, _ = model(x, n_spks=n_spks)
    finally:
        model._predict_rxs = orig
        model.recorr_plugin_from_est = saved_plug
    return out


@torch.no_grad()
def recorr_zero_R(model, x, n_spks):
    orig = model._prepare_wiener_stats

    def prep(x_ref, x_mf):
        orig(x_ref, x_mf)
        model._last_R_pack.zero_()
        model._last_diag.zero_()

    model._prepare_wiener_stats = prep
    try:
        out, _, _ = model(x, n_spks=n_spks)
    finally:
        model._prepare_wiener_stats = orig
    return out


def pack_mix_y(x_ref):
    return torch.stack([x_ref.real, x_ref.imag], dim=-1).unsqueeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-per-mix", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="exp_local/rxs_as_filter")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device

    recorr, full = load_model(
        "1ch_aishell1mix_var_2_5spk_recorr_v2.yaml",
        "1ch_aishell1mix_var_2_5spk_recorr_v2",
        device,
    )
    sr, _ = load_model(
        "1ch_aishell1mix_var_2_5spk_clean_both.yaml",
        "1ch_aishell1mix_var_2_5spk_clean_both",
        device,
    )
    stft = util_stft.STFT(**full["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=device, normalize=True)
    scp_dir = full["dataset"]["scp_dir"]
    half = int(recorr.recorr_smooth_frames)

    rows = []
    with torch.no_grad():
      for mixname in MIXES:
        d_dir = full["dataset"][mixname]["test"]
        ds = MyDataset(
            full["dataset"],
            partition="test",
            wave_scp_srcs=[os.path.join(scp_dir, mixname, s) for s in d_dir["spk"]],
            wave_scp_srcs_reverb=None,
            wave_scp_mix=os.path.join(scp_dir, mixname, d_dir["mixture"]),
            wave_scp_noise=None,
            dynamic_mixing=False,
        )
        idxs = pick_indices(len(ds), args.n_per_mix, args.seed)
        print(f"probe {mixname} n={len(idxs)}", flush=True)
        for i in idxs:  # noqa: E501
            batch = _collate([ds[i]])
            key = batch["key"][0]
            mix = batch["mixture"]
            mix_b = mix.unsqueeze(1) if mix.dim() == 2 else mix.permute(0, 2, 1)
            scale = mix_b.std(dim=-1, keepdim=True).clamp_min(1e-6)
            mix_b = (mix_b / scale).to(device)
            X = stft(mix_b, cplx=True)
            targets = [t.to(device) / scale.reshape(-1)[0] for t in batch["target"]]
            S = [stft(t, cplx=True) for t in targets]
            t_src = [istft(s_, cplx=True) for s_ in S]
            model_input = torch.cat([X.real, X.imag], dim=1)
            n_spks = batch["n_spks"].to(device)

            out_r, _, _ = recorr(model_input, n_spks=n_spks)
            out_s, _, _ = sr(model_input, n_spks=n_spks)
            if len(out_r) != len(S) or len(out_s) != len(S):
                continue
            out_z = recorr_zero_r(recorr, model_input, n_spks)
            out_R0 = recorr_zero_R(recorr, model_input, n_spks)
            # restore stats after ablations: re-run Recorr to refill xv
            out_r, _, _ = recorr(model_input, n_spks=n_spks)

            z_star = recorr.oracle_rxs(S)
            r_hat = recorr.last_recorr["rxs_final"]
            r_pr = recorr._rxs_from_y(out_r)
            r_ps = recorr._rxs_from_y(out_s)
            r_mix = recorr._rxs_from_y([pack_mix_y(recorr._last_X_ref)])
            s = recorr._last_stat_scale
            xv = recorr._last_xv
            R, tr = mixture_R(xv, half)

            def wisnr(z):
                rs = flat_to_r_unnorm(z, s)
                ys = [wiener_y(xv, r, R, tr, LOAD) for r in rs]
                return pit_sisnr(wavs_from_y(ys, istft), t_src)

            est_r = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_r]
            est_s = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_s]
            est_z = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_z]
            est_R0 = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_R0]
            row = {
                "key": key,
                "mix": mixname,
                "n_spks": int(n_spks[0]),
                "deep_recorr": pit_sisnr(est_r, t_src),
                "deep_sr": pit_sisnr(est_s, t_src),
                "deep_recorr_r0": pit_sisnr(est_z, t_src),
                "deep_recorr_R0": pit_sisnr(est_R0, t_src),
                "wf_oracle": wisnr(z_star),
                "wf_hat": wisnr(r_hat),
                "wf_recorr": wisnr(r_pr),
                "wf_sr": wisnr(r_ps),
                "wf_mix": wisnr(r_mix.expand_as(z_star)),
                "inter_oracle": inter_spk_mag_cos(z_star),
                "inter_hat": inter_spk_mag_cos(r_hat),
                "inter_recorr": inter_spk_mag_cos(r_pr),
                "inter_sr": inter_spk_mag_cos(r_ps),
                "inter_mix": inter_spk_mag_cos(r_mix.expand_as(z_star)),
            }
            rows.append(row)
            print(
                f"  {key[:40]:40s} deep R/S/r0/R0 {row['deep_recorr']:.1f}/{row['deep_sr']:.1f}/{row['deep_recorr_r0']:.1f}/{row['deep_recorr_R0']:.1f} "
                f"wf */hat/sr {row['wf_oracle']:.1f}/{row['wf_hat']:.1f}/{row['wf_sr']:.1f}",
                flush=True,
            )

    (out / "rows.json").write_text(json.dumps(rows, indent=2))
    keys = [
        "deep_recorr", "deep_sr", "deep_recorr_r0", "deep_recorr_R0",
        "wf_oracle", "wf_hat", "wf_recorr", "wf_sr", "wf_mix",
        "inter_oracle", "inter_hat", "inter_recorr", "inter_sr", "inter_mix",
    ]
    print("\n=== mean ===")
    header = f"{'mix':12s} n " + " ".join(f"{k:>10s}" for k in keys)
    print(header)
    by = {}
    for mixname in MIXES:
        sub = [r for r in rows if r["mix"] == mixname]
        if not sub:
            continue
        by[mixname] = {k: sum(r[k] for r in sub) / len(sub) for k in keys}
        by[mixname]["n"] = len(sub)
        print(
            f"{mixname:12s} {len(sub):1d} "
            + " ".join(f"{by[mixname][k]:10.2f}" for k in keys)
        )
    if rows:
        allm = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        by["ALL"] = allm
        by["ALL"]["n"] = len(rows)
        print(f"{'ALL':12s} {len(rows):1d} " + " ".join(f"{allm[k]:10.2f}" for k in keys))
    (out / "summary.json").write_text(json.dumps({"n": len(rows), "by": by, "rows": rows}, indent=2))
    print(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
