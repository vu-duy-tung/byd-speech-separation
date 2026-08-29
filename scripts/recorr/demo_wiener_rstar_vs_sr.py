#!/usr/bin/env python3
"""2mix demo: textbook local Wiener from oracle r* vs from SR-CorrNet Ŷ.

    R = smooth(x x^H),   r = smooth(x y*),   w = (R + λI)^{-1} r,   ŝ = w^H x

x is the same 3×3 TF neighborhood as SR-CorrNet (L=9). y is either the clean
source S (optimal linear filter) or SR-CorrNet's predicted speech (estimated
linear filter). R is always the mixture autocorrelation.

Previous probes used an equivalent conjugation (w^T x̃ with r = x̃* y). This
script applies the form requested: w^H x.
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import sys
import wave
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
K_SMOOTH = 12
L_TIME = 3
L_FREQ = 3
CENTER = 4  # i_freq=1, i_time=1


def si_snr(est, ref):
    est = est.flatten().float() - est.flatten().float().mean()
    ref = ref.flatten().float() - ref.flatten().float().mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    noise = est - proj
    return float(10.0 * torch.log10(proj.pow(2).sum() / (noise.pow(2).sum() + EPS) + EPS))


def scale_align(est, ref):
    est = est.flatten().float() - est.flatten().float().mean()
    ref = ref.flatten().float() - ref.flatten().float().mean()
    alpha = torch.dot(est, ref) / (ref.pow(2).sum() + EPS)
    return alpha * ref, est


def mse_raw(est, ref):
    e = est.flatten().float()
    r = ref.flatten().float()
    return float(torch.mean((e - r).pow(2)))


def mse_scale_aligned(est, ref):
    proj, est_c = scale_align(est, ref)
    return float(torch.mean((est_c - proj).pow(2)))


def stft_mse(y, s):
    return float(torch.mean((y - s).abs().pow(2)))


def pit_perm(est_wavs, tgt_wavs):
    n = len(tgt_wavs)
    best_p, best_v = None, None
    for perm in permutations(range(len(est_wavs)), n):
        val = sum(si_snr(est_wavs[perm[k]], tgt_wavs[k]) for k in range(n)) / n
        if best_v is None or val > best_v:
            best_v, best_p = val, perm
    return best_p, best_v


def load_sr(device):
    yaml_name = "1ch_aishell1mix_var_2_5spk_clean_both.yaml"
    ckpt_stem = "1ch_aishell1mix_var_2_5spk_clean_both"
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


def as_ft(z):
    """Any leading batch/channel dims → F, T."""
    while z.dim() > 2:
        z = z[0]
    return z


def est_to_cplx(e):
    y = torch.complex(e[..., 0], e[..., 1])
    return as_ft(y)


def wiener_from_r(x, r, R, tr, load):
    """x,r: L,F,T; R: L,L,F,T. Returns w (L,F,T) and ŝ (F,T) = w^H x."""
    L = x.shape[0]
    eye = torch.eye(L, device=x.device, dtype=x.dtype)
    R_l = R.permute(2, 3, 0, 1) + (load * tr + 1.0e-6).unsqueeze(-1).unsqueeze(-1) * eye
    w_ftl = torch.linalg.solve(R_l, r.permute(1, 2, 0).unsqueeze(-1)).squeeze(-1)
    w_ftl = torch.view_as_complex(torch.nan_to_num(torch.view_as_real(w_ftl)))
    y = (w_ftl.conj() * x.permute(1, 2, 0)).sum(dim=-1)
    y = torch.view_as_complex(torch.nan_to_num(torch.view_as_real(y)))
    w = w_ftl.permute(2, 0, 1).contiguous()
    return w, y


def tap_grid(vec9):
    """L=9 → 3×3 with high Δf on top, time left→right. vec9[i_f * 3 + i_t]."""
    g = np.zeros((3, 3), dtype=np.float64)
    for i_f in range(3):
        for i_t in range(3):
            row = 2 - i_f
            g[row, i_t] = float(vec9[i_f * L_TIME + i_t])
    return g.tolist()


def energy_weighted_w(w, weight):
    """w: L,F,T complex; weight: F,T → length-L complex mean."""
    p = weight.clamp_min(0)
    z = p.sum() + 1e-8
    return (w * p.unsqueeze(0)).sum(dim=(1, 2)) / z


def peak_bin(weight):
    flat = weight.reshape(-1)
    idx = int(torch.argmax(flat))
    F, T = weight.shape
    return idx // T, idx % T


def logmag(y, floor_db=-60.0):
    mag = 20.0 * np.log10(np.abs(y) + 1e-8)
    mag = np.clip(mag - mag.max(), floor_db, 0.0)
    return mag


def downsample2d(a, f_max=32, t_max=48):
    F, T = a.shape
    fs = max(1, int(np.ceil(F / f_max)))
    ts = max(1, int(np.ceil(T / t_max)))
    a = a[::fs, ::ts]
    return a[:f_max, :t_max]


def wav_bytes(x, sr=8000):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    peak = np.max(np.abs(x)) + 1e-8
    x = np.clip(x / peak * 0.89, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path, x, sr=8000):
    Path(path).write_bytes(wav_bytes(x, sr))


def pick_indices(n, k, seed):
    rng = np.random.RandomState(seed)
    k = min(k, n)
    return np.sort(rng.choice(n, size=k, replace=False)).tolist()


@torch.no_grad()
def run_clip(sr_model, stft, istft, batch, device):
    key = batch["key"][0]
    mix = batch["mixture"]
    mix_b = mix.unsqueeze(1) if mix.dim() == 2 else mix.permute(0, 2, 1)
    scale = mix_b.std(dim=-1, keepdim=True).clamp_min(1e-6)
    mix_b = (mix_b / scale).to(device)
    X = stft(mix_b, cplx=True)
    targets = [t.to(device) / scale.reshape(-1)[0] for t in batch["target"]]
    S = [as_ft(stft(t, cplx=True)) for t in targets]
    t_src = [istft(s.unsqueeze(0), cplx=True) for s in S]
    mix_wav = istft(as_ft(X).unsqueeze(0), cplx=True)
    if mix_wav.dim() > 1:
        mix_wav = mix_wav.reshape(-1)

    model_input = torch.cat([X.real, X.imag], dim=1)
    n_spks = batch["n_spks"].to(device)
    out_s, _, _ = sr_model(model_input, n_spks=n_spks)
    if len(out_s) != len(S):
        return None
    Y_sr = [est_to_cplx(e) for e in out_s]
    sr_wav = [istft(y.unsqueeze(0), cplx=True) for y in Y_sr]

    x_mf = sr_model._last_x_mf
    x = x_mf[0, 0]  # L, F, T
    L, F, T = x.shape
    R = torch.einsum("ift,jft->ijft", x, x.conj())
    R = smooth_time_box(R, K_SMOOTH)
    tr = torch.einsum("llft->ft", R).real / L

    def r_of(y):
        return smooth_time_box(x * y.conj().unsqueeze(0), K_SMOOTH)

    w_star, y_star = [], []
    for s in S:
        w, y = wiener_from_r(x, r_of(s), R, tr, LOAD)
        w_star.append(w)
        y_star.append(y)
    wav_star = [istft(y.unsqueeze(0), cplx=True) for y in y_star]

    w_est, y_est = [], []
    for y in Y_sr:
        w, yh = wiener_from_r(x, r_of(y), R, tr, LOAD)
        w_est.append(w)
        y_est.append(yh)
    wav_est = [istft(y.unsqueeze(0), cplx=True) for y in y_est]

    perm, _ = pit_perm(wav_est, t_src)
    w_est = [w_est[perm[k]] for k in range(2)]
    y_est = [y_est[perm[k]] for k in range(2)]
    wav_est = [wav_est[perm[k]] for k in range(2)]
    Y_sr_al = [Y_sr[perm[k]] for k in range(2)]
    sr_wav_al = [sr_wav[perm[k]] for k in range(2)]

    speakers = []
    for k in range(2):
        speakers.append(
            {
                "sisnr_oracle": si_snr(wav_star[k], t_src[k]),
                "sisnr_est": si_snr(wav_est[k], t_src[k]),
                "sisnr_mix": si_snr(mix_wav, t_src[k]),
                "sisnr_sr_deep": si_snr(sr_wav_al[k], t_src[k]),
                "mse_oracle": mse_raw(wav_star[k], t_src[k]),
                "mse_est": mse_raw(wav_est[k], t_src[k]),
                "mse_sa_oracle": mse_scale_aligned(wav_star[k], t_src[k]),
                "mse_sa_est": mse_scale_aligned(wav_est[k], t_src[k]),
                "stft_mse_oracle": stft_mse(y_star[k], S[k]),
                "stft_mse_est": stft_mse(y_est[k], S[k]),
            }
        )

    mean_or = 0.5 * (speakers[0]["sisnr_oracle"] + speakers[1]["sisnr_oracle"])
    mean_est = 0.5 * (speakers[0]["sisnr_est"] + speakers[1]["sisnr_est"])
    return {
        "key": key,
        "gap": mean_or - mean_est,
        "mean_oracle": mean_or,
        "mean_est": mean_est,
        "speakers": speakers,
        "payload": {
            "x": x,
            "S": S,
            "Y_sr": Y_sr_al,
            "w_star": w_star,
            "w_est": w_est,
            "y_star": y_star,
            "y_est": y_est,
            "wav_star": wav_star,
            "wav_est": wav_est,
            "t_src": t_src,
            "mix_wav": mix_wav,
            "sr_wav": sr_wav_al,
        },
    }


def pack_filters(payload):
    grids = []
    for k in range(2):
        wt = payload["S"][k].abs().pow(2)
        w_or = energy_weighted_w(payload["w_star"][k], wt)
        w_es = energy_weighted_w(payload["w_est"][k], wt)
        dw = (payload["w_star"][k] - payload["w_est"][k]).abs()
        d_mean = (dw * wt.unsqueeze(0)).sum(dim=(1, 2)) / (wt.sum() + 1e-8)
        fi, ti = peak_bin(wt)
        snap_or = payload["w_star"][k][:, fi, ti]
        snap_es = payload["w_est"][k][:, fi, ti]
        a = torch.view_as_real(w_or).flatten()
        b = torch.view_as_real(w_es).flatten()
        cos = float(
            torch.dot(a, b)
            / (a.norm() * b.norm() + 1e-8)
        )
        mag_cos = float(
            (w_or.abs() / (w_or.abs().norm() + 1e-8)).dot(
                w_es.abs() / (w_es.abs().norm() + 1e-8)
            )
        )
        grids.append(
            {
                "oracle_abs": tap_grid(w_or.abs().cpu().numpy()),
                "est_abs": tap_grid(w_es.abs().cpu().numpy()),
                "diff_abs": tap_grid(d_mean.cpu().numpy()),
                "oracle_snap": tap_grid(snap_or.abs().cpu().numpy()),
                "est_snap": tap_grid(snap_es.abs().cpu().numpy()),
                "peak_bin": [int(fi), int(ti)],
                "cosine_complex_mean": cos,
                "cosine_mag_mean": mag_cos,
            }
        )
    return grids


def pack_specs(payload):
    specs = []
    for k in range(2):
        specs.append(
            {
                "ref": downsample2d(logmag(payload["S"][k].cpu().numpy())).tolist(),
                "oracle": downsample2d(logmag(payload["y_star"][k].cpu().numpy())).tolist(),
                "est": downsample2d(logmag(payload["y_est"][k].cpu().numpy())).tolist(),
                "sr_deep": downsample2d(logmag(payload["Y_sr"][k].cpu().numpy())).tolist(),
            }
        )
    return specs


def to_np(wav):
    x = wav.detach().float().cpu().numpy().reshape(-1)
    return x


def demo_slice(wavs, sr=8000, seconds=3.0):
    """Peak-energy window so the canvas audio is short and audible."""
    mix = wavs["mix"]
    n = int(seconds * sr)
    if mix.shape[0] <= n:
        sl = slice(0, None)
        return {k: v for k, v in wavs.items()}, sl
    env = np.convolve(mix.astype(np.float64) ** 2, np.ones(sr) / sr, mode="same")
    c = int(np.argmax(env))
    a = max(0, c - n // 2)
    b = min(mix.shape[0], a + n)
    a = max(0, b - n)
    sl = slice(a, b)
    return {k: v[sl] for k, v in wavs.items()}, sl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--idx", type=int, default=None, help="Dump this dataset index only")
    p.add_argument("--out", default="exp_local/wiener_rstar_vs_sr_2mix")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device

    sr_model, full = load_sr(device)
    stft = util_stft.STFT(**full["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=device, normalize=True)
    scp_dir = full["dataset"]["scp_dir"]
    d_dir = full["dataset"]["2mix_clean"]["test"]
    ds = MyDataset(
        full["dataset"],
        partition="test",
        wave_scp_srcs=[os.path.join(scp_dir, "2mix_clean", s) for s in d_dir["spk"]],
        wave_scp_srcs_reverb=None,
        wave_scp_mix=os.path.join(scp_dir, "2mix_clean", d_dir["mixture"]),
        wave_scp_noise=None,
        dynamic_mixing=False,
    )
    idxs = [args.idx] if args.idx is not None else pick_indices(len(ds), args.n, args.seed)
    print(f"scan 2mix_clean n={len(idxs)} / {len(ds)}", flush=True)

    rows = []
    best = None
    with torch.no_grad():
        for i in idxs:
            batch = _collate([ds[i]])
            rec = run_clip(sr_model, stft, istft, batch, device)
            if rec is None:
                continue
            row = {
                "key": rec["key"],
                "idx": i,
                "gap": rec["gap"],
                "mean_oracle": rec["mean_oracle"],
                "mean_est": rec["mean_est"],
                "speakers": rec["speakers"],
            }
            rows.append(row)
            print(
                f"  {rec['key'][:48]:48s}  oracle {rec['mean_oracle']:6.2f}  "
                f"est {rec['mean_est']:6.2f}  Δ {rec['gap']:6.2f}  "
                f"sr-deep {(rec['speakers'][0]['sisnr_sr_deep']+rec['speakers'][1]['sisnr_sr_deep'])/2:6.2f}",
                flush=True,
            )
            # Collapse (one silent SR stream) inflates Δ; require both
            # streams to be predicted speech so r(Ŷ) is a real estimate.
            ok = (
                rec["mean_oracle"] > 8.0
                and min(s["sisnr_oracle"] for s in rec["speakers"]) > 5.0
                and min(s["sisnr_sr_deep"] for s in rec["speakers"]) > 6.0
                and min(s["sisnr_est"] for s in rec["speakers"]) > 4.0
            )
            if args.idx is not None:
                ok = True
            if ok and (best is None or rec["gap"] > best["gap"]):
                if best is not None:
                    del best["payload"]
                best = rec

    rows.sort(key=lambda r: -r["gap"])
    if args.idx is None:
        (out / "scan.json").write_text(json.dumps({"rows": rows}, indent=2))
    if best is None:
        raise SystemExit("no eligible clip")

    payload = best.pop("payload")
    grids = pack_filters(payload)
    specs = pack_specs(payload)
    wavs = {
        "mix": to_np(payload["mix_wav"]),
        "s1": to_np(payload["t_src"][0]),
        "s2": to_np(payload["t_src"][1]),
        "oracle1": to_np(payload["wav_star"][0]),
        "oracle2": to_np(payload["wav_star"][1]),
        "est1": to_np(payload["wav_est"][0]),
        "est2": to_np(payload["wav_est"][1]),
        "sr1": to_np(payload["sr_wav"][0]),
        "sr2": to_np(payload["sr_wav"][1]),
    }
    demo, sl = demo_slice(wavs)
    demo_dir = out / "best"
    demo_dir.mkdir(exist_ok=True)
    sr_rate = 8000
    audio_b64 = {}
    for name, x in demo.items():
        path = demo_dir / f"{name}.wav"
        write_wav(path, x, sr_rate)
        audio_b64[name] = "data:audio/wav;base64," + base64.b64encode(wav_bytes(x, sr_rate)).decode("ascii")

    mean = lambda key: 0.5 * (best["speakers"][0][key] + best["speakers"][1][key])
    artifact = {
        "key": best["key"],
        "slice": [int(sl.start or 0), int(sl.stop or len(wavs["mix"]))],
        "n_scanned": len(rows),
        "seed": args.seed,
        "formula": "w=(R+λI)^{-1} r,  s_hat = w^H x,  λ=0.05 tr(R)/L",
        "mean": {
            "sisnr_oracle": mean("sisnr_oracle"),
            "sisnr_est": mean("sisnr_est"),
            "sisnr_mix": mean("sisnr_mix"),
            "mse_oracle": mean("mse_oracle"),
            "mse_est": mean("mse_est"),
            "mse_sa_oracle": mean("mse_sa_oracle"),
            "mse_sa_est": mean("mse_sa_est"),
            "stft_mse_oracle": mean("stft_mse_oracle"),
            "stft_mse_est": mean("stft_mse_est"),
        },
        "speakers": best["speakers"],
        "grids": grids,
        "specs": specs,
        "scan_top": rows[:8],
        "audio": audio_b64,
    }
    (demo_dir / "artifact.json").write_text(json.dumps({k: v for k, v in artifact.items() if k != "audio"}, indent=2))
    (demo_dir / "artifact_with_audio.json").write_text(json.dumps(artifact))
    print("BEST", best["key"], "gap", f"{best['gap']:.2f}", "oracle", f"{best['mean_oracle']:.2f}", "est", f"{best['mean_est']:.2f}")
    print("wrote", demo_dir)


if __name__ == "__main__":
    main()
