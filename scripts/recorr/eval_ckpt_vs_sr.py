#!/usr/bin/env python3
"""Compare Recorr best ckpt vs SR-CorrNet and oracle linear Wiener on Aishell test."""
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


@torch.no_grad()
def forward_sisnr(model, istft, model_input, t_src, n_spks):
    out, _, _ = model(model_input, n_spks=n_spks)
    est = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out]
    return pit_sisnr(est, t_src)


def smooth_time(x, half):
    if half <= 0:
        return x
    T = x.shape[-1]
    csum = torch.cat([torch.zeros_like(x[..., :1]), x.cumsum(dim=-1)], dim=-1)
    idx = torch.arange(T, device=x.device)
    hi = torch.clamp(idx + half + 1, max=T)
    lo = torch.clamp(idx - half, min=0)
    denom = (hi - lo).to(x.real.dtype if x.is_complex() else x.dtype)
    return (csum[..., hi] - csum[..., lo]) / denom


def oracle_wiener(x_mf, s, half=12, load=0.05):
    L = x_mf.shape[0]
    xc = x_mf.conj()
    r = smooth_time(xc * s.unsqueeze(0), half)
    R = smooth_time(xc.unsqueeze(1) * x_mf.unsqueeze(0), half)
    tr = torch.einsum("llft->ft", R).real / L
    eye = torch.eye(L, device=x_mf.device, dtype=x_mf.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w = torch.linalg.solve(R_l, r.permute(1, 2, 0).unsqueeze(-1)).squeeze(-1)
    y = torch.einsum("lft,ftl->ft", x_mf, w)
    return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:5"
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 100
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
    scores = defaultdict(lambda: defaultdict(list))
    mixes = ("2mix_clean", "3mix_clean", "4mix_clean", "5mix_clean")
    for mixname in mixes:
        d_dir = full["dataset"][mixname]["test"]
        ds = MyDataset(
            full["dataset"], partition="test",
            wave_scp_srcs=[os.path.join(scp_dir, mixname, s) for s in d_dir["spk"]],
            wave_scp_srcs_reverb=None,
            wave_scp_mix=os.path.join(scp_dir, mixname, d_dir["mixture"]),
            wave_scp_noise=None, dynamic_mixing=False,
        )
        n = min(n_clips, len(ds))
        print(f"eval {mixname} n={n}", flush=True)
        for i in range(n):
            batch = _collate([ds[i]])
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
            x_mf = recorr._multiframe(X, recorr.L_p, recorr.L_f, recorr.L_h, recorr.L_l)[0, 0]
            scores[mixname]["mix"].append(
                sum(si_snr(istft(X[:, 0], cplx=True), t) for t in t_src) / len(t_src)
            )
            scores[mixname]["sr"].append(forward_sisnr(sr, istft, model_input, t_src, n_spks))
            scores[mixname]["recorr"].append(forward_sisnr(recorr, istft, model_input, t_src, n_spks))
            wf = []
            for s_k, t_k in zip(S, t_src):
                y = oracle_wiener(x_mf, s_k[0])
                wf.append(si_snr(istft(y.unsqueeze(0), cplx=True), t_k))
            scores[mixname]["wf_oracle"].append(sum(wf) / len(wf))

    print("\n=== SI-SNR dB  (PIT, oracle N) ===")
    print(f"{'mix':12s} {'n':>4s} {'mix':>8s} {'SR':>8s} {'Recorr':>8s} {'Δ vs SR':>8s} {'wf*':>8s}")
    sr_all, rec_all = [], []
    for mixname in mixes:
        rows = scores[mixname]
        n = len(rows["sr"])
        def m(k):
            return sum(rows[k]) / n
        d = m("recorr") - m("sr")
        print(f"{mixname:12s} {n:4d} {m('mix'):8.2f} {m('sr'):8.2f} {m('recorr'):8.2f} {d:+8.2f} {m('wf_oracle'):8.2f}")
        sr_all.extend(rows["sr"])
        rec_all.extend(rows["recorr"])
    print(f"{'ALL':12s} {len(sr_all):4d} {'':8s} {sum(sr_all)/len(sr_all):8.2f} "
          f"{sum(rec_all)/len(rec_all):8.2f} {sum(rec_all)/len(rec_all)-sum(sr_all)/len(sr_all):+8.2f}")
    beat = sum(a > b for a, b in zip(rec_all, sr_all))
    print(f"Recorr > SR on {beat}/{len(sr_all)} clips ({100*beat/len(sr_all):.1f}%)")


if __name__ == "__main__":
    main()
