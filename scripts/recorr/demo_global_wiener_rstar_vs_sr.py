#!/usr/bin/env python3
"""Global linear Wiener on the mixture waveform (not SR-CorrNet's 3×3 TF patch).

    R = E[x x^T],   r = E[x y],   w = (R + λI)^{-1} r,   ŝ = w^T x

x is a length-L snapshot of the mixture (L=512 samples = 64 ms at 8 kHz),
one filter for the whole clip. y is the clean source (oracle) or SR-CorrNet's
predicted waveform. R is always estimated from the mixture.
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
import torch.nn.functional as F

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
LOAD = 0.05
FIR_L = 512  # 64 ms at 8 kHz
SRATE = 8000


def si_snr(est, ref):
    est = est.flatten().float() - est.flatten().float().mean()
    ref = ref.flatten().float() - ref.flatten().float().mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    noise = est - proj
    return float(10.0 * torch.log10(proj.pow(2).sum() / (noise.pow(2).sum() + EPS) + EPS))


def mse_raw(est, ref):
    return float(torch.mean((est.flatten().float() - ref.flatten().float()).pow(2)))


def mse_scale_aligned(est, ref):
    est = est.flatten().float() - est.flatten().float().mean()
    ref = ref.flatten().float() - ref.flatten().float().mean()
    proj = (torch.dot(est, ref) / (ref.pow(2).sum() + EPS)) * ref
    return float(torch.mean((est - proj).pow(2)))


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
    full = util_system.parse_yaml(
        str(ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs" / yaml_name)
    )["config"]
    model = Model(**copy.deepcopy(full["model"])).to(device)
    ckpt = ROOT / "sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt"
    raw = torch.load(str(ckpt), map_location=device, weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    sd = _migrate_state_dict(_fix_compiled_state_dict(sd))
    sd, _ = filter_compatible_state_dict(model, sd)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, full


def as_ft(z):
    while z.dim() > 2:
        z = z[0]
    return z


def est_to_cplx(e):
    return as_ft(torch.complex(e[..., 0], e[..., 1]))


def to_1d(wav):
    return wav.reshape(-1).float()


@torch.no_grad()
def global_wiener(mix, target, L=FIR_L, load=LOAD):
    """One FIR for the clip: ŝ[n] = w^T mix[n-M : n+M]."""
    x = to_1d(mix)
    y = to_1d(target)
    n = x.numel()
    if y.numel() != n:
        m = min(n, y.numel())
        x, y, n = x[:m], y[:m], m
    M = L // 2
    xp = F.pad(x, (M, M))
    X = xp.unfold(0, L, 1)[:n]
    denom = float(n)
    R = (X.T @ X) / denom
    r = (X.T @ y) / denom
    tr = torch.trace(R) / L
    A = R + (load * tr + 1.0e-6) * torch.eye(L, device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(A, r)
    shat = X @ w
    return w, shat, R


def wav_bytes(x, sr=SRATE):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x - x.mean()
    peak = np.max(np.abs(x)) + 1e-8
    pcm = (np.clip(x / peak * 0.89, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path, x, sr=SRATE):
    Path(path).write_bytes(wav_bytes(x, sr))


def pick_indices(n, k, seed):
    rng = np.random.RandomState(seed)
    k = min(k, n)
    return np.sort(rng.choice(n, size=k, replace=False)).tolist()


def demo_slice(wavs, sr=SRATE, seconds=3.0):
    mix = wavs["mix"]
    n = int(seconds * sr)
    if mix.shape[0] <= n:
        return {k: v for k, v in wavs.items()}, slice(0, None)
    env = np.convolve(mix.astype(np.float64) ** 2, np.ones(sr) / sr, mode="same")
    c = int(np.argmax(env))
    a = max(0, c - n // 2)
    b = min(mix.shape[0], a + n)
    a = max(0, b - n)
    sl = slice(a, b)
    return {k: v[sl] for k, v in wavs.items()}, sl


def reshape_grid(w, rows=16, cols=32):
    v = np.asarray(w, dtype=np.float64).reshape(-1)
    need = rows * cols
    if v.size < need:
        v = np.pad(v, (0, need - v.size))
    g = v[:need].reshape(rows, cols)
    return g.tolist()


def downsample_ir(w, step=8):
    v = np.asarray(w, dtype=np.float64).reshape(-1)
    idx = np.arange(0, v.size, step)
    lags_ms = (idx - (v.size // 2)) / SRATE * 1000.0
    return lags_ms.tolist(), v[idx].tolist()


@torch.no_grad()
def run_clip(sr_model, stft, istft, batch, device):
    key = batch["key"][0]
    mix = batch["mixture"]
    mix_b = mix.unsqueeze(1) if mix.dim() == 2 else mix.permute(0, 2, 1)
    scale = mix_b.std(dim=-1, keepdim=True).clamp_min(1e-6)
    mix_b = (mix_b / scale).to(device)
    X = stft(mix_b, cplx=True)
    targets = [t.to(device) / scale.reshape(-1)[0] for t in batch["target"]]
    mix_wav = to_1d(mix_b)
    t_src = [to_1d(t) for t in targets]
    model_input = torch.cat([X.real, X.imag], dim=1)
    n_spks = batch["n_spks"].to(device)
    out_s, _, _ = sr_model(model_input, n_spks=n_spks)
    if len(out_s) != 2:
        return None
    sr_wav = [to_1d(istft(est_to_cplx(e).unsqueeze(0), cplx=True)) for e in out_s]
    n = min([mix_wav.numel()] + [t.numel() for t in t_src] + [y.numel() for y in sr_wav])
    mix_wav = mix_wav[:n]
    t_src = [t[:n] for t in t_src]
    sr_wav = [y[:n] for y in sr_wav]

    w_star, y_star = [], []
    for s in t_src:
        w, yh, R = global_wiener(mix_wav, s)
        w_star.append(w)
        y_star.append(yh)
        R_mix = R
    w_est, y_est = [], []
    for y in sr_wav:
        w, yh, _ = global_wiener(mix_wav, y)
        w_est.append(w)
        y_est.append(yh)

    perm, _ = pit_perm(y_est, t_src)
    w_est = [w_est[perm[k]] for k in range(2)]
    y_est = [y_est[perm[k]] for k in range(2)]
    sr_wav = [sr_wav[perm[k]] for k in range(2)]
    n2 = min([mix_wav.numel()] + [t.numel() for t in t_src + y_star + y_est + sr_wav])
    mix_wav = mix_wav[:n2]
    t_src = [t[:n2] for t in t_src]
    y_star = [t[:n2] for t in y_star]
    y_est = [t[:n2] for t in y_est]
    sr_wav = [t[:n2] for t in sr_wav]

    speakers = []
    for k in range(2):
        speakers.append(
            {
                "sisnr_oracle": si_snr(y_star[k], t_src[k]),
                "sisnr_est": si_snr(y_est[k], t_src[k]),
                "sisnr_mix": si_snr(mix_wav, t_src[k]),
                "sisnr_sr_deep": si_snr(sr_wav[k], t_src[k]),
                "mse_oracle": mse_raw(y_star[k], t_src[k]),
                "mse_est": mse_raw(y_est[k], t_src[k]),
                "mse_sa_oracle": mse_scale_aligned(y_star[k], t_src[k]),
                "mse_sa_est": mse_scale_aligned(y_est[k], t_src[k]),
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
            "mix": mix_wav,
            "t_src": t_src,
            "sr_wav": sr_wav,
            "w_star": w_star,
            "w_est": w_est,
            "y_star": y_star,
            "y_est": y_est,
            "R": R_mix,
        },
    }


def pack_filters(payload):
    grids = []
    for k in range(2):
        wo = payload["w_star"][k].detach().cpu().numpy()
        we = payload["w_est"][k].detach().cpu().numpy()
        lags, ir_o = downsample_ir(wo)
        _, ir_e = downsample_ir(we)
        cos = float(
            np.dot(wo, we) / (np.linalg.norm(wo) * np.linalg.norm(we) + 1e-12)
        )
        grids.append(
            {
                "oracle_grid": reshape_grid(wo),
                "est_grid": reshape_grid(we),
                "lags_ms": [round(x, 2) for x in lags],
                "ir_oracle": [round(x, 5) for x in ir_o],
                "ir_est": [round(x, 5) for x in ir_e],
                "cosine": round(cos, 4),
                "l2_oracle": round(float(np.linalg.norm(wo)), 4),
                "l2_est": round(float(np.linalg.norm(we)), 4),
            }
        )
    R = payload["R"].detach().cpu().numpy()
    step = max(1, R.shape[0] // 32)
    Rds = R[::step, ::step][:32, :32]
    rmax = float(np.max(np.abs(Rds))) + 1e-12
    return grids, (Rds / rmax).round(3).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--idx", type=int, default=None)
    p.add_argument("--out", default="exp_local/global_wiener_rstar_vs_sr")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sr_model, full = load_sr(args.device)
    stft = util_stft.STFT(**full["stft"], device=args.device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=args.device, normalize=True)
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
    print(f"global Wiener L={FIR_L}  2mix n={len(idxs)} / {len(ds)}", flush=True)

    rows, best = [], None
    with torch.no_grad():
        for i in idxs:
            rec = run_clip(sr_model, stft, istft, _collate([ds[i]]), args.device)
            if rec is None:
                continue
            row = {k: rec[k] for k in ("key", "gap", "mean_oracle", "mean_est", "speakers")}
            row["idx"] = i
            rows.append(row)
            print(
                f"  {rec['key'][:48]:48s}  oracle {rec['mean_oracle']:6.2f}  "
                f"est {rec['mean_est']:6.2f}  Δ {rec['gap']:6.2f}  "
                f"sr-deep {(rec['speakers'][0]['sisnr_sr_deep']+rec['speakers'][1]['sisnr_sr_deep'])/2:6.2f}",
                flush=True,
            )
            ok = (
                rec["mean_oracle"] > 4.0
                and min(s["sisnr_sr_deep"] for s in rec["speakers"]) > 6.0
                and min(s["sisnr_est"] for s in rec["speakers"]) > 0.0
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
    grids, R_img = pack_filters(payload)
    wavs = {
        "mix": payload["mix"].cpu().numpy(),
        "s1": payload["t_src"][0].cpu().numpy(),
        "s2": payload["t_src"][1].cpu().numpy(),
        "oracle1": payload["y_star"][0].cpu().numpy(),
        "oracle2": payload["y_star"][1].cpu().numpy(),
        "est1": payload["y_est"][0].cpu().numpy(),
        "est2": payload["y_est"][1].cpu().numpy(),
    }
    demo, sl = demo_slice(wavs)
    demo_dir = out / "best"
    demo_dir.mkdir(exist_ok=True)
    audio = {}
    for name, x in demo.items():
        write_wav(demo_dir / f"{name}.wav", x)
        audio[name] = "data:audio/wav;base64," + base64.b64encode(wav_bytes(x)).decode("ascii")

    def mean(key):
        return 0.5 * (best["speakers"][0][key] + best["speakers"][1][key])

    artifact = {
        "key": best["key"],
        "L": FIR_L,
        "formula": "global FIR: w=(R+λI)^{-1} r,  s_hat = w^T x_window,  L=512 (64 ms)",
        "slice": [int(sl.start or 0), int(sl.stop or len(wavs["mix"]))],
        "n_scanned": len(rows),
        "mean": {
            "sisnr_oracle": mean("sisnr_oracle"),
            "sisnr_est": mean("sisnr_est"),
            "sisnr_mix": mean("sisnr_mix"),
            "mse_oracle": mean("mse_oracle"),
            "mse_est": mean("mse_est"),
            "mse_sa_oracle": mean("mse_sa_oracle"),
            "mse_sa_est": mean("mse_sa_est"),
        },
        "speakers": best["speakers"],
        "grids": grids,
        "R": R_img,
        "scan_top": rows[:8],
        "audio": audio,
    }
    slim = {k: v for k, v in artifact.items() if k != "audio"}
    (demo_dir / "artifact.json").write_text(json.dumps(slim, indent=2))
    (demo_dir / "artifact_with_audio.json").write_text(json.dumps(artifact))
    print(
        "BEST", best["key"],
        "gap", f"{best['gap']:.2f}",
        "oracle", f"{best['mean_oracle']:.2f}",
        "est", f"{best['mean_est']:.2f}",
    )
    print("wrote", demo_dir)


if __name__ == "__main__":
    main()
