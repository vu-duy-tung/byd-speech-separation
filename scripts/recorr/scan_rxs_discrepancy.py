#!/usr/bin/env python3
"""Score RecorrNet vs SR-CorrNet mixture–source correlation on Aishell1Mix.

SR-CorrNet never predicts r_xs. Both models do emit Ŷ, so the comparable
statistic is the plugin correlation in RecorrNet's training space:

    r(Ŷ) = smooth(x̃* Ŷ) / s     (same K=12 box, same scale as oracle r*)

RecorrNet also has an explicit r-head r̂. This script reports speech-bin
cosine / MSE of {r̂, r(Ŷ_recorr), r(Ŷ_SR), r(X)} vs oracle r* = smooth(x̃* S)/s,
plus PIT SI-SNR, then dumps downsampled TF maps for the strongest clips.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")

from sr_corrnet.models.SR_CorrNet_SS.dataset import MyDataset, _collate
from sr_corrnet.models.SR_CorrNet_SS.loss import _corr_mse_cos, _pit_corr_perm, _speech_corr_mask
from sr_corrnet.models.SR_CorrNet_SS.model import Model
from sr_corrnet.utils import util_stft, util_system
from sr_corrnet.utils.util_engine import (
    _fix_compiled_state_dict,
    _migrate_state_dict,
    filter_compatible_state_dict,
)

EPS = 1.0e-8
CENTER = 4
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
    best_perm = None
    for perm in permutations(range(len(est_wavs)), n):
        val = sum(si_snr(est_wavs[perm[k]], tgt_wavs[k]) for k in range(n)) / n
        if best is None or val > best:
            best, best_perm = val, list(perm)
    return best, best_perm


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


def pack_mixture_as_y(x_ref):
    """Wrap mixture STFT as a one-stream filtering() tensor (B, 1, F, T, 2)."""
    return torch.stack([x_ref.real, x_ref.imag], dim=-1).unsqueeze(1)


def downsample2d(x, f_out=32, t_out=80):
    """x: (F, T) float → (f_out, t_out) via adaptive avg pool."""
    t = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    y = F.adaptive_avg_pool2d(t, (f_out, t_out)).squeeze()
    return y.cpu().numpy().astype(np.float32)


def quantize01(x, n=100):
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.round(x * n).astype(np.int16).tolist()


def center_mag(r):
    """r: (..., 2ML) real-view → |center tap|."""
    re = r[..., 2 * CENTER]
    im = r[..., 2 * CENTER + 1]
    return torch.sqrt(re.pow(2) + im.pow(2) + 1.0e-12)


def tap_energy(r, mask):
    """Mean |r_tap| on speech bins. r: (T, F, 2ML), mask: (T, F) → (9,)."""
    mag = r.reshape(*r.shape[:-1], 9, 2).norm(dim=-1)
    w = mask.to(mag.dtype).unsqueeze(-1)
    num = (mag * w).sum(dim=(0, 1))
    den = w.sum(dim=(0, 1)).clamp_min(1.0)
    return (num / den).cpu().numpy()


def align_pred(pred, perm):
    idx = torch.as_tensor(perm, device=pred.device)
    return pred.index_select(1, idx)


def speech_frac(mask):
    return float(mask.float().mean().item())


@torch.no_grad()
def score_clip(recorr, sr, istft, model_input, X, S, t_src, n_spks):
    out_r, _, _ = recorr(model_input, n_spks=n_spks)
    out_s, _, _ = sr(model_input, n_spks=n_spks)
    if len(out_r) != len(S) or len(out_s) != len(S):
        return None

    z_star = recorr.oracle_rxs(S)
    r_hat = recorr.last_recorr.get("rxs_final")
    r_plug_r0 = recorr.last_recorr.get("rxs_plugin")
    r_plug_r = recorr._rxs_from_y(out_r)
    r_plug_s = recorr._rxs_from_y(out_s)
    y_mix = pack_mixture_as_y(recorr._last_X_ref)
    r_mix = recorr._rxs_from_y([y_mix])

    est_r = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_r]
    est_s = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out_s]
    sisnr_r, _ = pit_sisnr(est_r, t_src)
    sisnr_s, _ = pit_sisnr(est_s, t_src)
    sisnr_m = sum(si_snr(istft(X[:, 0], cplx=True), t) for t in t_src) / len(t_src)

    perm_hat = _pit_corr_perm(r_hat, z_star)
    perm_pr = _pit_corr_perm(r_plug_r, z_star)
    perm_ps = _pit_corr_perm(r_plug_s, z_star)
    r_hat_a = align_pred(r_hat, perm_hat)
    r_pr_a = align_pred(r_plug_r, perm_pr)
    r_ps_a = align_pred(r_plug_s, perm_ps)
    if r_plug_r0 is not None:
        perm_p0 = _pit_corr_perm(r_plug_r0, z_star)
        r_p0_a = align_pred(r_plug_r0, perm_p0)
    else:
        r_p0_a = r_pr_a

    mse_hat, cos_hat = _corr_mse_cos(r_hat_a, z_star)
    mse_pr, cos_pr = _corr_mse_cos(r_pr_a, z_star)
    mse_ps, cos_ps = _corr_mse_cos(r_ps_a, z_star)
    mse_p0, cos_p0 = _corr_mse_cos(r_p0_a, z_star)
    r_mix_n = r_mix.expand_as(z_star)
    mse_mix, cos_mix = _corr_mse_cos(r_mix_n, z_star)
    mag = lambda r: r.reshape(*r.shape[:-1], 9, 2).norm(dim=-1)
    _, cos_hat_mag = _corr_mse_cos(mag(r_hat_a), mag(z_star))
    _, cos_pr_mag = _corr_mse_cos(mag(r_pr_a), mag(z_star))
    _, cos_ps_mag = _corr_mse_cos(mag(r_ps_a), mag(z_star))

    mask = _speech_corr_mask(z_star)
    mix_mag = torch.sqrt(X[:, 0].real.pow(2) + X[:, 0].imag.pow(2) + 1.0e-12)[0]

    pack = {
        "sisnr_recorr": sisnr_r,
        "sisnr_sr": sisnr_s,
        "sisnr_mix": sisnr_m,
        "cos_hat": float(cos_hat),
        "cos_recorr": float(cos_pr),
        "cos_recorr_pass1": float(cos_p0),
        "cos_sr": float(cos_ps),
        "cos_mix": float(cos_mix),
        "cos_hat_mag": float(cos_hat_mag),
        "cos_recorr_mag": float(cos_pr_mag),
        "cos_sr_mag": float(cos_ps_mag),
        "mse_hat": float(mse_hat),
        "mse_recorr": float(mse_pr),
        "mse_sr": float(mse_ps),
        "mse_mix": float(mse_mix),
        "speech_frac": speech_frac(mask),
        "n_frames": int(z_star.shape[2]),
        "n_freq": int(z_star.shape[3]),
        "_z_star": z_star,
        "_r_hat": r_hat_a,
        "_r_recorr": r_pr_a,
        "_r_sr": r_ps_a,
        "_r_mix": r_mix,
        "_mask": mask,
        "_mix_mag": mix_mag,
    }
    pack["d_cos"] = pack["cos_recorr"] - pack["cos_sr"]
    pack["d_cos_hat"] = pack["cos_hat"] - pack["cos_sr"]
    pack["d_sisnr"] = sisnr_r - sisnr_s
    return pack


def viz_payload(pack, key, mixname, f_out=32, t_out=80):
    z = pack["_z_star"][0]
    n = z.shape[0]
    mask = pack["_mask"][0]
    energy = mask.float().sum(dim=(1, 2))
    keep = torch.topk(energy, k=min(2, n)).indices.tolist()
    per_spk = []
    for k in keep:
        mk = mask[k]
        cos_r = torch.nan_to_num(
            F.cosine_similarity(pack["_r_recorr"][0, k], z[k], dim=-1), nan=0.0
        )
        cos_s = torch.nan_to_num(
            F.cosine_similarity(pack["_r_sr"][0, k], z[k], dim=-1), nan=0.0
        )
        cos_h = torch.nan_to_num(
            F.cosine_similarity(pack["_r_hat"][0, k], z[k], dim=-1), nan=0.0
        )
        mag_star = center_mag(z[k])
        mag_r = center_mag(pack["_r_recorr"][0, k])
        mag_s = center_mag(pack["_r_sr"][0, k])
        mag_h = center_mag(pack["_r_hat"][0, k])
        mag_m = center_mag(pack["_r_mix"][0, 0])
        peak = float(mag_star.max().clamp_min(1.0e-6))
        time_cos_r = (cos_r * mk).sum(dim=1) / mk.sum(dim=1).clamp_min(1).to(cos_r.dtype)
        time_cos_s = (cos_s * mk).sum(dim=1) / mk.sum(dim=1).clamp_min(1).to(cos_s.dtype)
        per_spk.append(
            {
                "spk": k,
                "oracle_c": quantize01(downsample2d(mag_star.T, f_out, t_out) / peak),
                "recorr_c": quantize01(downsample2d(mag_r.T, f_out, t_out) / peak),
                "sr_c": quantize01(downsample2d(mag_s.T, f_out, t_out) / peak),
                "hat_c": quantize01(downsample2d(mag_h.T, f_out, t_out) / peak),
                "mix_c": quantize01(downsample2d(mag_m.T, f_out, t_out) / peak),
                "cos_recorr": quantize01((downsample2d(cos_r.T, f_out, t_out) + 1.0) * 0.5),
                "cos_sr": quantize01((downsample2d(cos_s.T, f_out, t_out) + 1.0) * 0.5),
                "cos_hat": quantize01((downsample2d(cos_h.T, f_out, t_out) + 1.0) * 0.5),
                "time_cos_recorr": [
                    round(float(x), 3)
                    for x in F.adaptive_avg_pool1d(
                        time_cos_r.view(1, 1, -1), t_out
                    ).view(-1).cpu()
                ],
                "time_cos_sr": [
                    round(float(x), 3)
                    for x in F.adaptive_avg_pool1d(
                        time_cos_s.view(1, 1, -1), t_out
                    ).view(-1).cpu()
                ],
                "tap_oracle": [round(float(x), 4) for x in tap_energy(z[k], mk)],
                "tap_recorr": [round(float(x), 4) for x in tap_energy(pack["_r_recorr"][0, k], mk)],
                "tap_sr": [round(float(x), 4) for x in tap_energy(pack["_r_sr"][0, k], mk)],
                "tap_hat": [round(float(x), 4) for x in tap_energy(pack["_r_hat"][0, k], mk)],
            }
        )
    mix_peak = float(pack["_mix_mag"].max().clamp_min(1.0e-8))
    mix_db = (pack["_mix_mag"] / mix_peak).clamp_min(1.0e-4).log10()
    mix_db = (mix_db - mix_db.min()) / (mix_db.max() - mix_db.min() + 1.0e-8)
    return {
        "key": key,
        "mix": mixname,
        "n_spks": n,
        "duration_s": round(pack["n_frames"] * 64 / 8000, 3),
        "sisnr_recorr": round(pack["sisnr_recorr"], 3),
        "sisnr_sr": round(pack["sisnr_sr"], 3),
        "d_sisnr": round(pack["d_sisnr"], 3),
        "cos_hat": round(pack["cos_hat"], 4),
        "cos_recorr": round(pack["cos_recorr"], 4),
        "cos_sr": round(pack["cos_sr"], 4),
        "cos_mix": round(pack["cos_mix"], 4),
        "d_cos": round(pack["d_cos"], 4),
        "d_cos_hat": round(pack["d_cos_hat"], 4),
        "speech_frac": round(pack["speech_frac"], 3),
        "f_out": f_out,
        "t_out": t_out,
        "mix_db": quantize01(downsample2d(mix_db, f_out, t_out)),
        "speakers": per_spk,
    }


def pick_indices(n, k, seed):
    rng = np.random.RandomState(seed)
    k = min(k, n)
    return np.sort(rng.choice(n, size=k, replace=False)).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-per-mix", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="exp_local/rxs_discrepancy")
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

    rows = []
    viz_cache = {}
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
        print(f"scan {mixname} n={len(idxs)}/{len(ds)}", flush=True)
        for j, i in enumerate(idxs):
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
            try:
                pack = score_clip(recorr, sr, istft, model_input, X, S, t_src, n_spks)
            except Exception as exc:
                print(f"  skip {key}: {exc}", flush=True)
                continue
            if pack is None:
                continue
            row = {
                "key": key,
                "mix": mixname,
                "n_spks": int(n_spks[0]),
                "idx": i,
                **{k: pack[k] for k in pack if not k.startswith("_")},
            }
            rows.append(row)
            viz_cache[(mixname, key)] = pack
            if (j + 1) % 10 == 0:
                print(
                    f"  {j+1}/{len(idxs)} last {key} d_cos={row['d_cos']:+.3f} "
                    f"d_sisnr={row['d_sisnr']:+.2f}",
                    flush=True,
                )

    rows.sort(key=lambda r: r["d_cos"], reverse=True)
    summary_path = out / "ranking.json"
    summary_path.write_text(json.dumps(rows, indent=2))
    print(f"wrote {summary_path} n={len(rows)}", flush=True)

    winners = [
        r
        for r in rows
        if r["d_sisnr"] > 0.3
        and r["d_cos"] > 0.5
        and r["sisnr_recorr"] > 4.0
        and r["sisnr_sr"] > 4.0
        and 3.5 <= r["n_frames"] * 64 / 8000 <= 12.0
    ]
    picked = []
    used_prefix = set()
    for mixname in MIXES:
        cand = [r for r in winners if r["mix"] == mixname]
        for r in cand:
            prefix = r["key"].split("_")[0][:12]
            if prefix in used_prefix:
                continue
            picked.append(r)
            used_prefix.add(prefix)
            break
        else:
            if cand:
                picked.append(cand[0])
    extra = [r for r in winners if r not in picked]
    while len(picked) < 5 and extra:
        picked.append(extra.pop(0))
    picked = picked[:5]
    print("picked:", [(r["mix"], r["key"], round(r["d_cos"], 3), round(r["d_sisnr"], 2)) for r in picked], flush=True)

    viz = []
    for r in picked:
        pack = viz_cache.get((r["mix"], r["key"]))
        if pack is None:
            continue
        viz.append(viz_payload(pack, r["key"], r["mix"]))
    (out / "viz_samples.json").write_text(json.dumps(viz))
    print(f"wrote {out / 'viz_samples.json'} n={len(viz)}", flush=True)

    print("\n=== mean cosine vs oracle r* (speech bins) ===")
    print(f"{'mix':12s} {'n':>4s} {'hat':>7s} {'rec':>7s} {'sr':>7s} {'|hat|':>7s} {'|sr|':>7s} {'Δcos':>7s} {'Δsnr':>7s}")
    for mixname in MIXES:
        sub = [r for r in rows if r["mix"] == mixname]
        if not sub:
            continue
        n = len(sub)
        def m(k):
            return sum(r[k] for r in sub) / n
        print(
            f"{mixname:12s} {n:4d} {m('cos_hat'):7.3f} {m('cos_recorr'):7.3f} "
            f"{m('cos_sr'):7.3f} {m('cos_hat_mag'):7.3f} {m('cos_sr_mag'):7.3f} "
            f"{m('d_cos'):+7.3f} {m('d_sisnr'):+7.2f}"
        )
    n = len(rows)
    if n:
        def m(k):
            return sum(r[k] for r in rows) / n
        print(
            f"{'ALL':12s} {n:4d} {m('cos_hat'):7.3f} {m('cos_recorr'):7.3f} "
            f"{m('cos_sr'):7.3f} {m('cos_hat_mag'):7.3f} {m('cos_sr_mag'):7.3f} "
            f"{m('d_cos'):+7.3f} {m('d_sisnr'):+7.2f}"
        )
        beat = sum(r["d_cos"] > 0 for r in rows)
        print(f"Recorr plugin r closer to r* on {beat}/{n} clips")


if __name__ == "__main__":
    main()
