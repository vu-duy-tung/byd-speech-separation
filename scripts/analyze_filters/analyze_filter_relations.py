#!/usr/bin/env python3
"""Analyze pairwise relationships among SR-CorrNet speaker filters on a few mixes.

Loads best_model.pth, hooks FilterEstimator, and for each mixture reports:
  - magnitude cosine similarity between speakers
  - soft exclusivity (product of magnitudes)
  - center-tap sum vs identity (energy conservation)
  - winner-takes-all TF coverage
  - complex inner-product cosine
Also writes TF magnitude maps and |H_i| vs |H_j| scatters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    REPO_ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_3spk.yaml"
)
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_3spk/"
    "scratch_weights/best_model.pth"
)
SCP_ROOT = REPO_ROOT / "data/scp/scp_aishell1mix"


def parse_scp(path: Path) -> List[Tuple[str, str]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, wav = line.split(maxsplit=1)
            rows.append((key, wav))
    return rows


def pick_mixtures(n: int = 5) -> List[Tuple[str, str, int]]:
    """Pick a small diverse set: 3x 2mix + 2x 3mix by default."""
    picks: List[Tuple[str, str, int]] = []
    for nspk, count in ((2, 3), (3, 2)):
        scp = SCP_ROOT / f"{nspk}mix" / "tt_mix.scp"
        rows = parse_scp(scp)
        for key, wav in rows[:count]:
            picks.append((key, wav, nspk))
            if len(picks) >= n:
                return picks
    return picks[:n]


def complex_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine between flattened complex tensors via Re(<a,b>) / norms."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    num = torch.real(torch.vdot(a, b)).item()
    den = (a.norm().item() * b.norm().item()) + 1e-12
    return float(num / den)


def mag_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.abs().reshape(-1).float()
    b = b.abs().reshape(-1).float()
    num = torch.dot(a, b).item()
    den = (a.norm().item() * b.norm().item()) + 1e-12
    return float(num / den)


def pearson_mag(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.abs().reshape(-1).float()
    b = b.abs().reshape(-1).float()
    a = a - a.mean()
    b = b - b.mean()
    den = (a.norm().item() * b.norm().item()) + 1e-12
    return float(torch.dot(a, b).item() / den)


def soft_exclusivity(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """Low product / high max => speakers claim distinct TF bins."""
    ma = a.abs().float()
    mb = b.abs().float()
    prod = (ma * mb).mean().item()
    mean_a = ma.mean().item()
    mean_b = mb.mean().item()
    # Normalized product relative to independent magnitudes
    indep = mean_a * mean_b + 1e-12
    return {
        "mean_mag_product": float(prod),
        "mean_mag_a": float(mean_a),
        "mean_mag_b": float(mean_b),
        "product_over_indep": float(prod / indep),
        "mean_min_over_max": float((torch.minimum(ma, mb) / (torch.maximum(ma, mb) + 1e-12)).mean().item()),
    }


def center_tap_index(taps_freq=(1, 1), taps_frame=(1, 1)) -> int:
    # W layout from _multiframe: flatten (L_freq, L_time) with L_time fastest.
    l_h, l_l = taps_freq
    l_p, l_f = taps_frame
    l_time = l_p + l_f + 1
    i_freq = l_h  # center freq offset
    i_time = l_p  # center time offset
    return int(i_freq * l_time + i_time)


def analyze_filters(
    filters: List[torch.Tensor],
    mixture_mf: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """filters: list[N] of complex (B, Mo, M, W, F, T)."""
    N = len(filters)
    # Squeeze batch/mic dims for 1ch: (W, F, T)
    Hs = [f[0, 0, 0].detach().cpu() for f in filters]  # W,F,T
    w_c = center_tap_index()
    H_center = [H[w_c] for H in Hs]  # F,T each
    # Energy over taps: RMS magnitude across W
    H_rms = [H.abs().pow(2).mean(dim=0).sqrt() for H in Hs]  # F,T

    pair_stats = []
    for i in range(N):
        for j in range(i + 1, N):
            ex_c = soft_exclusivity(H_center[i], H_center[j])
            ex_r = soft_exclusivity(H_rms[i], H_rms[j])
            pair_stats.append(
                {
                    "pair": [i, j],
                    "mag_cosine_center": mag_cosine(H_center[i], H_center[j]),
                    "mag_cosine_rms": mag_cosine(H_rms[i], H_rms[j]),
                    "complex_cosine_center": complex_cosine(H_center[i], H_center[j]),
                    "complex_cosine_full": complex_cosine(Hs[i], Hs[j]),
                    "pearson_mag_center": pearson_mag(H_center[i], H_center[j]),
                    "pearson_mag_rms": pearson_mag(H_rms[i], H_rms[j]),
                    "exclusivity_center": ex_c,
                    "exclusivity_rms": ex_r,
                }
            )

    # Stack center mags: (N, F, T)
    stack = torch.stack([h.abs() for h in H_center], dim=0)
    winner = stack.argmax(dim=0)
    coverage = [(winner == k).float().mean().item() for k in range(N)]
    # Softmax-style share of magnitude
    share = stack / (stack.sum(dim=0, keepdim=True) + 1e-12)
    mean_share = share.mean(dim=(1, 2)).tolist()
    # Sum of center filters (complex) — identity-like if partition of unity
    H_sum = torch.stack(H_center, dim=0).sum(dim=0)  # F,T
    sum_mag_mean = H_sum.abs().mean().item()
    sum_real_mean = H_sum.real.mean().item()
    sum_imag_mean = H_sum.imag.mean().item()
    # Distance of sum to 1+0j
    identity_err = (H_sum - 1).abs().mean().item()

    # Per-speaker filter energy
    spk_energy = [float(H.abs().pow(2).mean().item()) for H in Hs]
    center_energy = [float(H.abs().pow(2).mean().item()) for H in H_center]
    # Fraction of energy in center tap
    center_frac = [
        float(H[w_c].abs().pow(2).sum().item() / (H.abs().pow(2).sum().item() + 1e-12))
        for H in Hs
    ]

    return {
        "n_spks": N,
        "shape_per_spk": list(Hs[0].shape),
        "center_tap": w_c,
        "spk_filter_energy": spk_energy,
        "center_tap_energy": center_energy,
        "center_tap_energy_fraction": center_frac,
        "winner_coverage": coverage,
        "mean_mag_share": mean_share,
        "sum_center_abs_mean": sum_mag_mean,
        "sum_center_real_mean": sum_real_mean,
        "sum_center_imag_mean": sum_imag_mean,
        "sum_center_identity_err": identity_err,
        "pairs": pair_stats,
        "_H_center": H_center,
        "_H_rms": H_rms,
        "_winner": winner,
    }


def plot_utt(
    key: str,
    stats: Dict[str, Any],
    out_dir: Path,
    mix_mag: Optional[np.ndarray] = None,
) -> None:
    H_center: List[torch.Tensor] = stats["_H_center"]
    H_rms: List[torch.Tensor] = stats["_H_rms"]
    winner: torch.Tensor = stats["_winner"]
    N = len(H_center)
    F, T = H_center[0].shape

    fig, axes = plt.subplots(N + 2, 2, figsize=(12, 2.4 * (N + 2)), constrained_layout=True)
    if N + 2 == 1:
        axes = np.array([[axes[0], axes[1]]])

    for k in range(N):
        mag = H_center[k].abs().numpy()
        im = axes[k, 0].imshow(mag, origin="lower", aspect="auto", cmap="magma")
        axes[k, 0].set_title(f"{key} | center-tap |H_{k}|")
        axes[k, 0].set_ylabel("freq")
        fig.colorbar(im, ax=axes[k, 0], fraction=0.046)
        im2 = axes[k, 1].imshow(H_rms[k].numpy(), origin="lower", aspect="auto", cmap="magma")
        axes[k, 1].set_title(f"tap-RMS |H_{k}|")
        fig.colorbar(im2, ax=axes[k, 1], fraction=0.046)

    # Winner map
    imw = axes[N, 0].imshow(winner.numpy(), origin="lower", aspect="auto", cmap="tab10", vmin=0, vmax=max(N - 1, 1))
    axes[N, 0].set_title("argmax_k |H_k| (center)")
    fig.colorbar(imw, ax=axes[N, 0], fraction=0.046)
    sum_abs = torch.stack([h.abs() for h in H_center], dim=0).sum(dim=0).numpy()
    ims = axes[N, 1].imshow(sum_abs, origin="lower", aspect="auto", cmap="viridis")
    axes[N, 1].set_title(r"$\sum_k |H_k|$ (center)")
    fig.colorbar(ims, ax=axes[N, 1], fraction=0.046)

    # Scatter |Hi| vs |Hj| for first pair (or all pairs overlaid for N=2)
    ax_sc = axes[N + 1, 0]
    ax_sc.set_title("|H_i| vs |H_j| (center, subsampled)")
    rng = np.random.default_rng(0)
    for i in range(N):
        for j in range(i + 1, N):
            xi = H_center[i].abs().numpy().reshape(-1)
            xj = H_center[j].abs().numpy().reshape(-1)
            idx = rng.choice(xi.size, size=min(4000, xi.size), replace=False)
            ax_sc.scatter(xi[idx], xj[idx], s=2, alpha=0.25, label=f"({i},{j})")
    lim = max(ax_sc.get_xlim()[1], ax_sc.get_ylim()[1])
    ax_sc.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.5)
    ax_sc.set_xlabel("|H_i|")
    ax_sc.set_ylabel("|H_j|")
    ax_sc.legend(markerscale=4, fontsize=8)

    ax_m = axes[N + 1, 1]
    if mix_mag is not None:
        imm = ax_m.imshow(mix_mag, origin="lower", aspect="auto", cmap="magma")
        ax_m.set_title("mixture |STFT|")
        ax_m.set_xlabel("frame")
        fig.colorbar(imm, ax=ax_m, fraction=0.046)
    else:
        ax_m.axis("off")

    for ax in axes[: N + 1, :].ravel():
        ax.set_xlabel("frame")

    fig.savefig(out_dir / f"{key}_filters.png", dpi=140)
    plt.close(fig)


@torch.inference_mode()
def run_one(
    model_wrap,
    wav_path: str,
    device: str,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    from sr_corrnet import SSInference  # noqa: F401 — model_wrap is SSInference

    wav, _ = librosa.load(wav_path, sr=model_wrap.engine.fs, mono=True)
    wav_t = torch.from_numpy(wav.astype(np.float32))
    wav_t = wav_t / (wav_t.std() + 1e-8)

    # STFT path matching process_waveform
    mixture_stft = model_wrap.engine.stft(wav_t.unsqueeze(0).to(device), cplx=True)  # (M,F,T)
    mix_mag = mixture_stft[0].abs().detach().cpu().numpy()

    x = torch.cat([mixture_stft.real, mixture_stft.imag], dim=0)  # (2M,F,T)
    nn_model = model_wrap.engine.model

    captured: Dict[str, Any] = {}

    def _hook(_m, _inp, out):
        # out: list[N] of (B, Mo, M, W, F, T)
        captured["m"] = [t.detach() for t in out]

    handle = nn_model.filter_estim.register_forward_hook(_hook)
    try:
        out, _, pres = nn_model(x, n_spks=None)
    finally:
        handle.remove()

    filters = captured.get("m", [])
    # Drop near-zero inactive filter slots if they remain after unknown-N selection.
    active = []
    for f in filters:
        if f.abs().mean().item() > 1e-6:
            active.append(f)
    if not active:
        active = filters

    stats = analyze_filters(active)
    # Presence probs if available
    if isinstance(pres, dict) and "probs" in pres and len(pres["probs"]):
        probs = pres["probs"]
        if torch.is_tensor(probs):
            stats["presence_probs"] = probs.detach().float().cpu().reshape(-1).tolist()
    stats["n_filters_raw"] = len(filters)
    stats["n_filters_active"] = len(active)
    stats["n_est_outputs"] = len(out) if out is not None else 0
    return stats, mix_mag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out_dir", type=Path, default=REPO_ROOT / "exp_local/filter_analysis")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_utts", type=int, default=5)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    from sr_corrnet import SSInference

    print(f"Loading model from {args.checkpoint}")
    model = SSInference.from_pretrained(
        config=str(args.config),
        checkpoint_path=str(args.checkpoint),
        device=args.device,
    )
    model.engine.model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    picks = pick_mixtures(args.n_utts)
    print(f"Analyzing {len(picks)} mixtures -> {args.out_dir}")

    all_rows = []
    for key, wav, nspk in picks:
        print(f"  {key} (gt n_spks={nspk})")
        stats, mix_mag = run_one(model, wav, args.device)
        plot_utt(key, stats, args.out_dir, mix_mag=mix_mag)
        # Drop non-serializable tensors
        row = {k: v for k, v in stats.items() if not k.startswith("_")}
        row["utt_id"] = key
        row["wav"] = wav
        row["gt_n_spks"] = nspk
        all_rows.append(row)
        # Compact console summary
        print(
            f"    active_filters={row['n_filters_active']}  "
            f"identity_err={row['sum_center_identity_err']:.3f}  "
            f"sum|H|={row['sum_center_abs_mean']:.3f}  "
            f"coverage={[round(c, 3) for c in row['winner_coverage']]}"
        )
        for p in row["pairs"]:
            print(
                f"    pair{p['pair']}: mag_cos={p['mag_cosine_center']:.3f}  "
                f"cplx_cos={p['complex_cosine_center']:.3f}  "
                f"pearson={p['pearson_mag_center']:.3f}  "
                f"prod/indep={p['exclusivity_center']['product_over_indep']:.3f}  "
                f"min/max={p['exclusivity_center']['mean_min_over_max']:.3f}"
            )

    summary_path = args.out_dir / "filter_relation_summary.json"
    with summary_path.open("w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Wrote {summary_path}")

    # Aggregate pairwise stats
    mag_cos, cplx_cos, pearson, prod_ratio = [], [], [], []
    for row in all_rows:
        for p in row["pairs"]:
            mag_cos.append(p["mag_cosine_center"])
            cplx_cos.append(p["complex_cosine_center"])
            pearson.append(p["pearson_mag_center"])
            prod_ratio.append(p["exclusivity_center"]["product_over_indep"])
    agg = {
        "n_utts": len(all_rows),
        "n_pairs": len(mag_cos),
        "mag_cosine_center_mean": float(np.mean(mag_cos)) if mag_cos else None,
        "complex_cosine_center_mean": float(np.mean(cplx_cos)) if cplx_cos else None,
        "pearson_mag_center_mean": float(np.mean(pearson)) if pearson else None,
        "product_over_indep_mean": float(np.mean(prod_ratio)) if prod_ratio else None,
        "identity_err_mean": float(np.mean([r["sum_center_identity_err"] for r in all_rows])),
        "sum_abs_mean": float(np.mean([r["sum_center_abs_mean"] for r in all_rows])),
        "center_tap_frac_mean": float(
            np.mean([np.mean(r["center_tap_energy_fraction"]) for r in all_rows])
        ),
    }
    with (args.out_dir / "aggregate.json").open("w") as f:
        json.dump(agg, f, indent=2)
    print("Aggregate:", json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
