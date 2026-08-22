#!/usr/bin/env python3
"""Is the linear filter implied by RecorrNet's *current* statistics trustworthy?

RecorrNet-v2 does not store the full multi-frame covariance. Per TF bin it
keeps (same K=12 box smooth + trace-style scale as the model):

    r_xs  = smooth(x̃* S) / s          ∈ C^{ML}     (oracle; data has S)
    r_xx  = smooth(x̃* X) / s          ∈ C^{ML}     (center column of R_xx)
    s     = mean_l smooth(|x̃_l|²)

The MSE-optimal linear filter in this neighborhood is unique given the *matrix*:

    w* = (R̄_xx + λI)^{-1} r̄_xs,   R̄_xx = smooth(x̃* x̃ᵀ)

(r_xx, r_xs) is a strictly smaller coordinate: one column of R, not R. This
script answers three questions on real Aishell test clips:

  1. Apply linear filters (full Wiener, diagonal, matched, and every filter
     you can form from (r_xx, r_xs) alone) and score SI-SNR vs mixture / SR.
  2. Pathology of w*: condition number, |w| tails, fraction of clips where
     Wiener loses to the mixture.
  3. Can a linear map even *predict* w* from concat(r_xs, r_xx)? If not, the
     deep Δw head is being asked to invent the missing off-diagonals of R —
     and a fine-tune can fail because the statistic never determined a
     trustworthy teacher, not because the head was too small.

No training. Oracle S is used only because it is in the dataset.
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
K_SMOOTH = 12
DIAG_LOAD = 0.05
CENTER = 4  # 3×3 neighborhood, L_h=L_l=L_p=L_f=1; tap 4 is the current bin


def si_snr(est: torch.Tensor, ref: torch.Tensor) -> float:
    est = est.flatten().float()
    ref = ref.flatten().float()
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    noise = est - proj
    return float(10.0 * torch.log10(proj.pow(2).sum() / (noise.pow(2).sum() + EPS) + EPS))


def smooth_time(x: torch.Tensor, half: int) -> torch.Tensor:
    if half <= 0:
        return x
    T = x.shape[-1]
    csum = torch.cat([torch.zeros_like(x[..., :1]), x.cumsum(dim=-1)], dim=-1)
    idx = torch.arange(T, device=x.device)
    hi = torch.clamp(idx + half + 1, max=T)
    lo = torch.clamp(idx - half, min=0)
    denom = (hi - lo).to(x.real.dtype if x.is_complex() else x.dtype)
    return (csum[..., hi] - csum[..., lo]) / denom


def apply_w(x_mf: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x_mf (L,F,T), w (F,T,L) → Ŷ (F,T)."""
    y = torch.einsum("lft,ftl->ft", x_mf, w)
    return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def stats(x_mf: torch.Tensor, s: torch.Tensor, x_ref: torch.Tensor, half: int):
    """x_mf (L,F,T), s/x_ref (F,T). Returns dict of complex tensors."""
    L = x_mf.shape[0]
    xc = x_mf.conj()
    r_xs = smooth_time(xc * s.unsqueeze(0), half)                          # L,F,T
    r_xx = smooth_time(xc * x_ref.unsqueeze(0), half)                      # L,F,T  center col of R
    R = smooth_time(xc.unsqueeze(1) * x_mf.unsqueeze(0), half)             # L,L,F,T
    diag = smooth_time(x_mf.abs().pow(2), half)                            # L,F,T
    scale = diag.mean(dim=0).clamp_min(1.0e-8)                             # F,T  (model s)
    tr = torch.einsum("llft->ft", R).real / L
    return dict(r_xs=r_xs, r_xx=r_xx, R=R, diag=diag, scale=scale, tr=tr)


def w_full_wiener(st, load: float) -> torch.Tensor:
    R, r, tr = st["R"], st["r_xs"], st["tr"]
    L = r.shape[0]
    eye = torch.eye(L, device=r.device, dtype=r.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w = torch.linalg.solve(R_l, r.permute(1, 2, 0).unsqueeze(-1)).squeeze(-1)
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)


def w_diag(st, load: float) -> torch.Tensor:
    d = st["diag"] + load * st["tr"].unsqueeze(0) + 1.0e-6
    w = (st["r_xs"] / d).permute(1, 2, 0)
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)


def w_matched(st) -> torch.Tensor:
    return st["r_xs"].permute(1, 2, 0)


def w_elem_current(st, load: float) -> torch.Tensor:
    """Naive use of the stored pair: w = r_xs / (r_xx + λ). Elementwise, not a solve."""
    den = st["r_xx"] + load * st["scale"].unsqueeze(0)
    # r_xx[center] is ~1 after /s; other taps are small. Guard zeros.
    den = den.clone()
    den = den + 1.0e-4 * (den.abs() < 1.0e-4).to(den.dtype)
    w = (st["r_xs"] / den).permute(1, 2, 0)
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)


def w_rank1_from_row(st, load: float) -> torch.Tensor:
    """Wiener under R ≈ u u^H / u_c  with u = r_xx (the only matrix RecorrNet has).

    Sherman-Morrison on (α uu^H + λI)^{-1} r, α = 1 / u_c.
    This is the unique Hermitian rank-1 completion of the observed column
    that is consistent with a single snapshot — i.e. the most you can get
    from (r_xx, r_xs) without inventing off-diagonals.
    """
    u = st["r_xx"]                                      # L,F,T
    r = st["r_xs"]
    # Hermitian rank-1: R ≈ u u^H / |u_c|
    # (λI + α u u^H)^{-1} r = r/λ − α (u^H r) u / (λ(λ + α ||u||²))
    lam = load * st["tr"] + 1.0e-6
    lam = lam.real if lam.is_complex() else lam
    alpha = 1.0 / u[CENTER].abs().clamp_min(1.0e-6)
    uHu = u.abs().pow(2).sum(dim=0)                     # F,T
    uHr = (u.conj() * r).sum(dim=0)                     # F,T
    denom = lam * (lam + alpha * uHu)
    w = r / lam.unsqueeze(0) - (alpha * uHr / denom).unsqueeze(0) * u
    return torch.nan_to_num(w.permute(1, 2, 0), nan=0.0, posinf=0.0, neginf=0.0)


def w_utt_ls(x_mf: torch.Tensor, s: torch.Tensor, load: float) -> torch.Tensor:
    """One linear filter per frequency, pooled over the whole clip (stable LS).

    R_f = E_t[x̃* x̃ᵀ], r_f = E_t[x̃* S] — the linear filter the data actually
    supports if we drop per-frame nonstationarity.
    """
    L, F, T = x_mf.shape
    xc = x_mf.conj()
    R = torch.einsum("lft,kft->flk", xc, x_mf) / T
    r = torch.einsum("lft,ft->fl", xc, s) / T
    tr = torch.einsum("fll->f", R).real / L
    eye = torch.eye(L, device=x_mf.device, dtype=x_mf.dtype)
    R_l = R + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w_f = torch.linalg.solve(R_l, r.unsqueeze(-1)).squeeze(-1)  # F,L
    return w_f.unsqueeze(1).expand(F, T, L).contiguous()


def cond_and_mag(st, w_star: torch.Tensor, load: float):
    R, tr = st["R"], st["tr"]
    L = R.shape[0]
    eye = torch.eye(L, device=R.device, dtype=R.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    T = R_l.shape[1]
    step = max(T // 32, 1)
    Rh = 0.5 * (R_l[:, ::step] + R_l[:, ::step].transpose(-1, -2).conj())
    ev = torch.linalg.eigvalsh(Rh)
    ev = ev.real.clamp_min(1.0e-12)
    cond = (ev[..., -1] / ev[..., 0]).float()
    mag = w_star.abs().float()
    return dict(
        log10_cond_p50=float(cond.median().log10()),
        log10_cond_p90=float(cond.quantile(0.90).log10()),
        abs_w_p50=float(mag.median()),
        abs_w_p99=float(mag.quantile(0.99)),
        abs_w_max=float(mag.max()),
    )


def cplx_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean cosine over last dim, averaged over all other axes. a,b (..., L)."""
    num = (a.conj() * b).real.sum(dim=-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + EPS
    return float((num / den).mean())


def load_sr(device: str, stem: str):
    yaml_path = ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml"
    full = util_system.parse_yaml(str(yaml_path))["config"]
    model = Model(**copy.deepcopy(full["model"])).to(device)
    ckpt = ROOT / f"sr_corrnet/checkpoints/SS/{stem}/model.pt"
    raw = torch.load(str(ckpt), map_location=device, weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    sd = _migrate_state_dict(_fix_compiled_state_dict(sd))
    sd, _ = filter_compatible_state_dict(model, sd)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, full


@torch.no_grad()
def sr_w_and_sisnr(model, istft, model_input, x_mf, target_src, n_spks):
    """Return (mean SI-SNR, list of w_nn as (F,T,L) per source, PIT perm)."""
    out, _, _ = model(model_input, n_spks=n_spks)
    # Re-run filter head path: model.filtering uses last forward's internals.
    # Easier: ISTFT SI-SNR + extract filters from a second hook.
    est = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in out]
    n = len(target_src)
    best, best_perm = None, None
    for perm in permutations(range(len(est)), n):
        val = sum(si_snr(est[perm[k]], target_src[k]) for k in range(n)) / n
        if best is None or val > best:
            best, best_perm = val, perm
    # w from FilterEstimator on a fresh forward is awkward; recover w by
    # least-squares of Ŷ against x̃ per bin (the effective applied filter).
    # Ŷ_ft ≈ w^T x̃_ft  →  underdetermined. Skip exact w_nn geometry; SI-SNR only.
    return best


def feat_from_current(st) -> torch.Tensor:
    """concat(r_xs, r_xx) as real vector (F,T, 4L)."""
    r = torch.view_as_real(st["r_xs"].permute(1, 2, 0).contiguous())  # F,T,L,2
    u = torch.view_as_real(st["r_xx"].permute(1, 2, 0).contiguous())
    return torch.cat([r.flatten(-2), u.flatten(-2)], dim=-1)


def target_from_w(w: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(w.contiguous()).flatten(-2)  # F,T,2L


def ridge_predict(Xtr, Ytr, Xte, lam=1e-2):
    """Y ≈ X A, complex-as-real. X (N,P), Y (N,Q)."""
    P = Xtr.shape[1]
    xtx = Xtr.T @ Xtr
    xtx = xtx + lam * torch.eye(P, device=Xtr.device, dtype=Xtr.dtype)
    A = torch.linalg.solve(xtx, Xtr.T @ Ytr)
    pred = Xte @ A
    return pred


def pack_xy(feats, targs, step=4):
    x = feats[:, ::step].reshape(-1, feats.shape[-1])
    y = targs[:, ::step].reshape(-1, targs.shape[-1])
    # drop non-finite
    ok = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
    return x[ok], y[ok]


def mean_cos_rows(a, b):
    num = (a * b).sum(-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + EPS
    return float((num / den).mean())


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:5"
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    torch.manual_seed(0)

    model, full = load_sr(device, "1ch_WSJ_var_2_5spk")
    stft = util_stft.STFT(**full["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=device, normalize=True)

    filters = [
        "mix (input)",
        "sr  WSJ-init (oracle N)",
        "lin  full Wiener  (R,r) K=12",
        "lin  utterance LS (pooled R)",
        "lin  diagonal Wiener",
        "lin  matched w=r_xs",
        "lin  elem r_xs/r_xx  [current pair]",
        "lin  rank1(r_xx) Wiener [current pair]",
    ]

    scores = defaultdict(lambda: defaultdict(list))
    patho = defaultdict(list)
    cos_w = defaultdict(lambda: defaultdict(list))
    # regression pools (held-out by clip index)
    pool = defaultdict(lambda: {"feat": [], "wstar": [], "wutt": []})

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
        for i in range(min(n_clips, len(ds))):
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

            x_mf_b = model._multiframe(X, model.L_p, model.L_f, model.L_h, model.L_l)
            x_mf = x_mf_b[0, 0]  # L, F, T
            x_ref = X[0, 0]

            scores[mixname]["mix (input)"].append(
                sum(si_snr(istft(X[:, 0], cplx=True), t) for t in t_src) / len(t_src)
            )
            scores[mixname]["sr  WSJ-init (oracle N)"].append(
                sr_w_and_sisnr(model, istft, model_input, x_mf, t_src, n_spks)
            )

            clip_feat = []
            clip_wstar = []
            clip_wutt = []
            lin = {}
            for k, s_k in enumerate(S):
                st = stats(x_mf, s_k[0], x_ref, K_SMOOTH)
                w_star = w_full_wiener(st, DIAG_LOAD)
                w_utt = w_utt_ls(x_mf, s_k[0], DIAG_LOAD)
                ws = {
                    "lin  full Wiener  (R,r) K=12": w_star,
                    "lin  utterance LS (pooled R)": w_utt,
                    "lin  diagonal Wiener": w_diag(st, DIAG_LOAD),
                    "lin  matched w=r_xs": w_matched(st),
                    "lin  elem r_xs/r_xx  [current pair]": w_elem_current(st, DIAG_LOAD),
                    "lin  rank1(r_xx) Wiener [current pair]": w_rank1_from_row(st, DIAG_LOAD),
                }
                for name, w in ws.items():
                    y = apply_w(x_mf, w)
                    lin.setdefault(name, []).append(si_snr(istft(y.unsqueeze(0), cplx=True), t_src[k]))
                    if name != "lin  full Wiener  (R,r) K=12":
                        cos_w[mixname][name].append(cplx_cos(w, w_star))
                patho[mixname].append(cond_and_mag(st, w_star, DIAG_LOAD))
                clip_feat.append(feat_from_current(st).cpu())
                clip_wstar.append(target_from_w(w_star).cpu())
                clip_wutt.append(target_from_w(w_utt).cpu())

            for name, vals in lin.items():
                scores[mixname][name].append(sum(vals) / len(vals))

            pool[mixname]["feat"].append(clip_feat[0])
            pool[mixname]["wstar"].append(clip_wstar[0])
            pool[mixname]["wutt"].append(clip_wutt[0])

    print("\n========== 1. SI-SNR of linear filters from oracle (S, X) ==========")
    print("full Wiener uses the matrix R RecorrNet does NOT store.")
    print("rows marked [current pair] use only (r_xs, r_xx) that the model keeps.\n")
    for mixname, rows in scores.items():
        print(f"=== {mixname}  n={len(next(iter(rows.values())))}  mean SI-SNR dB ===")
        mix_m = sum(rows["mix (input)"]) / len(rows["mix (input)"])
        for name in filters:
            vals = rows[name]
            m = sum(vals) / len(vals)
            beat_mix = sum(v > mix_m for v in vals) / len(vals)
            print(f"  {name:44s} {m:7.2f}   (clip>mix {100*beat_mix:5.1f}%)")
        print()

    print("========== 2. Pathology of the full per-bin Wiener teacher w* ==========\n")
    for mixname, items in patho.items():
        keys = items[0].keys()
        print(f"=== {mixname} ===")
        for k in keys:
            m = sum(d[k] for d in items) / len(items)
            print(f"  {k:18s} {m:10.3f}")
        # clips where full Wiener < mix
        wf = scores[mixname]["lin  full Wiener  (R,r) K=12"]
        mx = scores[mixname]["mix (input)"]
        worse = sum(a < b for a, b in zip(wf, mx))
        print(f"  clips Wiener < mix     {worse}/{len(wf)}")
        print()

    print("========== 3. Cosine(w_from_current_stats, w*_full_Wiener) ==========\n")
    for mixname, rows in cos_w.items():
        print(f"=== {mixname} ===")
        for name, vals in rows.items():
            print(f"  {name:44s} {sum(vals)/len(vals):6.3f}")
        print()

    print("========== 4. Linear prediction of w* from concat(r_xs, r_xx) ==========")
    print("Fit on first 75% clips, test on last 25%. Features = current RecorrNet")
    print("coordinates only. Target = full Wiener w*  OR  utterance LS w.\n")
    for mixname, buf in pool.items():
        n = len(buf["feat"])
        ntr = max(int(0.75 * n), n - 4)
        Xtr, Ytr, Xte, Yte = [], [], [], []
        Xtru, Ytru, Xteu, Yteu = [], [], [], []
        for i, (f, ys, yu) in enumerate(zip(buf["feat"], buf["wstar"], buf["wutt"])):
            x, y = pack_xy(f, ys)
            xu, yu_ = pack_xy(f, yu)
            if i < ntr:
                Xtr.append(x); Ytr.append(y)
                Xtru.append(xu); Ytru.append(yu_)
            else:
                Xte.append(x); Yte.append(y)
                Xteu.append(xu); Yteu.append(yu_)
        Xtr = torch.cat(Xtr); Ytr = torch.cat(Ytr)
        Xte = torch.cat(Xte); Yte = torch.cat(Yte)
        Xtru = torch.cat(Xtru); Ytru = torch.cat(Ytru)
        Xteu = torch.cat(Xteu); Yteu = torch.cat(Yteu)
        pred_star = ridge_predict(Xtr, Ytr, Xte)
        pred_utt = ridge_predict(Xtru, Ytru, Xteu)
        # in-sample for diagnosis
        pred_star_tr = ridge_predict(Xtr, Ytr, Xtr)
        print(f"=== {mixname}  train_clips={ntr} test_clips={n-ntr}  bins_te={Xte.shape[0]} ===")
        print(f"  predict w*  (full Wiener)   cos train={mean_cos_rows(pred_star_tr, Ytr):.3f}  "
              f"cos test={mean_cos_rows(pred_star, Yte):.3f}")
        print(f"  predict w   (utterance LS)  cos test={mean_cos_rows(pred_utt, Yteu):.3f}")
        # ablation: features = r_xs only
        P = Xtr.shape[1]
        half = P // 2
        pred_r = ridge_predict(Xtr[:, :half], Ytr, Xte[:, :half])
        print(f"  predict w* from r_xs only   cos test={mean_cos_rows(pred_r, Yte):.3f}")
        print()

    print("Reading the tables")
    print("  - If full Wiener >> SR and >> mix: the *matrix* pair is a trustworthy")
    print("    linear teacher. Failure of RecorrNet is then about not using R.")
    print("  - If [current pair] rows sit at mix level: (r_xs, r_xx) do not determine")
    print("    a useful linear filter. Conditioning a deep Δw on them can still work")
    print("    only if the net invents the missing R — that is a hard FT target.")
    print("  - If ridge cos(test) is low: even a linear readout cannot recover w*")
    print("    from the stored coordinates. The statistic is not a sufficient")
    print("    descriptor of the linear teacher.")


if __name__ == "__main__":
    main()
