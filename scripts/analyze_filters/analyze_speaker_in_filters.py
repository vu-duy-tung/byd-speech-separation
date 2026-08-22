#!/usr/bin/env python3
"""Test whether SR-CorrNet filters carry speaker identity.

Method
------
1. Take 2mix test clips that share known speaker IDs.
2. Infer filters; assign each estimated stream to a GT source via SI-SDR.
3. Summarize each matched filter as a time-averaged center-tap magnitude
   spectrum  |H|(f)  (length F=65).
4. Compare cosine similarity of these spectra:
   - same speaker, different mixes / different utterances
   - different speakers
   - same stream, first-half vs second-half of one mix (content continuity)

If filters encode speaker characteristics, same-speaker sims should exceed
different-speaker sims by a clear margin (beyond the half/half baseline).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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
SCP_ROOT = REPO_ROOT / "data/scp/scp_aishell1mix/2mix"
SPK_RE = re.compile(r"(S\d{4})")
CENTER_TAP = 4  # taps_freq=taps_frame=[1,1]


def parse_scp(path: Path) -> Dict[str, str]:
    out = {}
    with path.open() as f:
        for line in f:
            k, v = line.split()
            out[k] = v
    return out


def spks_in_key(key: str) -> List[str]:
    return SPK_RE.findall(key)


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    dot = torch.sum(est * ref)
    s_target = dot * ref / (torch.sum(ref**2) + eps)
    e_noise = est - s_target
    return float(10 * torch.log10((torch.sum(s_target**2) + eps) / (torch.sum(e_noise**2) + eps)))


def best_perm_sisdr(ests: List[torch.Tensor], refs: List[torch.Tensor]) -> List[int]:
    """Return perm p such that ests[i] matches refs[p[i]]."""
    n = len(ests)
    assert n == 2, "this script uses 2mix"
    # try both permutations; maximize sum SI-SDR
    best_score, best = -1e9, [0, 1]
    for perm in ([0, 1], [1, 0]):
        score = si_sdr(ests[0], refs[perm[0]]) + si_sdr(ests[1], refs[perm[1]])
        if score > best_score:
            best_score, best = score, perm
    return best  # est_i -> ref_best[i]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@torch.inference_mode()
def infer_filters(model, mix_wav: np.ndarray):
    device = model.device
    nn = model.engine.model
    yt = torch.from_numpy(mix_wav.astype(np.float32))
    yt = yt / (yt.std() + 1e-8)
    stft = model.engine.stft(yt.unsqueeze(0).to(device), cplx=True)
    x = torch.cat([stft.real, stft.imag], 0)
    capt = {}
    h = nn.filter_estim.register_forward_hook(lambda m, i, o: capt.update(m=[t.detach() for t in o]))
    out, _, _ = nn(x, n_spks=None)
    h.remove()
    # waveforms for matching
    waves = []
    for o in out:
        c = torch.complex(o[0, 0, ..., 0], o[0, 0, ..., 1])  # F,T
        w = model.engine.istft(c, cplx=True, squeeze=True).detach().cpu()
        waves.append(w)
    filters = [f[0, 0, 0, CENTER_TAP].detach().cpu() for f in capt["m"]]  # each F,T complex
    return filters, waves


def spectrum_profile(H: torch.Tensor, t0: int = 0, t1: int | None = None) -> np.ndarray:
    """Time-averaged |H|(f)."""
    if t1 is None:
        t1 = H.shape[1]
    return H[:, t0:t1].abs().mean(dim=1).numpy()


def main() -> None:
    out_dir = REPO_ROOT / "exp_local/filter_analysis_speaker"
    out_dir.mkdir(parents=True, exist_ok=True)

    mix_scp = parse_scp(SCP_ROOT / "tt_mix.scp")
    s1_scp = parse_scp(SCP_ROOT / "tt_s1.scp")
    s2_scp = parse_scp(SCP_ROOT / "tt_s2.scp")

    # speakers -> list of (key, which_slot_in_key 0/1)
    by_spk: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for key in mix_scp:
        spks = spks_in_key(key)
        if len(spks) != 2:
            continue
        by_spk[spks[0]].append((key, 0))
        by_spk[spks[1]].append((key, 1))

    # pick 4 frequent speakers, 6 mixes each
    speakers = [s for s, v in sorted(by_spk.items(), key=lambda x: -len(x[1]))[:4]]
    n_per = 6
    print("Target speakers:", speakers)

    from sr_corrnet import SSInference

    model = SSInference.from_pretrained(
        config=str(DEFAULT_CONFIG),
        checkpoint_path=str(DEFAULT_CHECKPOINT),
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    model.engine.model.eval()
    fs = model.engine.fs

    # records: list of dicts with spk, key, profile, half_a, half_b
    records = []
    used_keys = set()
    for spk in speakers:
        # diversify interferers: take first n_per unique keys for this spk
        for key, slot_in_key in by_spk[spk]:
            if key in used_keys and False:
                pass
            if sum(1 for r in records if r["spk"] == spk) >= n_per:
                break
            # load
            mix, _ = librosa.load(mix_scp[key], sr=fs, mono=True)
            ref1, _ = librosa.load(s1_scp[key], sr=fs, mono=True)
            ref2, _ = librosa.load(s2_scp[key], sr=fs, mono=True)
            # GT source order in scp is s1/s2; speaker identity from key order
            # key = uttA_uttB → s1 is A, s2 is B (standard LibriMix/Aishell1Mix)
            key_spks = spks_in_key(key)
            ref_by_spk = {key_spks[0]: ref1, key_spks[1]: ref2}
            if spk not in ref_by_spk:
                continue

            filters, est_waves = infer_filters(model, mix)
            # match est -> refs (s1, s2 order)
            refs = [
                torch.from_numpy(ref1.astype(np.float32)),
                torch.from_numpy(ref2.astype(np.float32)),
            ]
            # pad/trim est to ref len
            L = refs[0].numel()
            ests = []
            for w in est_waves:
                if w.numel() >= L:
                    ests.append(w[:L])
                else:
                    ests.append(torch.nn.functional.pad(w, (0, L - w.numel())))
            perm = best_perm_sisdr(ests, refs)  # est_i matches refs[perm[i]]
            # which est index matches our target speaker?
            target_ref_idx = 0 if key_spks[0] == spk else 1
            est_idx = perm.index(target_ref_idx)
            H = filters[est_idx]  # F,T
            T = H.shape[1]
            mid = T // 2
            # SI-SDR of match (sanity)
            sdr = si_sdr(ests[est_idx], refs[target_ref_idx])
            records.append(
                {
                    "spk": spk,
                    "key": key,
                    "interferer": key_spks[1 - target_ref_idx],
                    "est_idx": est_idx,
                    "si_sdr": sdr,
                    "profile": spectrum_profile(H),
                    "half_a": spectrum_profile(H, 0, mid),
                    "half_b": spectrum_profile(H, mid, T),
                }
            )
            print(f"  {spk} | {key[:48]} | interferer={key_spks[1-target_ref_idx]} | "
                  f"est={est_idx} SI-SDR={sdr:.1f}dB")

    # pairwise similarities
    same, diff, half = [], [], []
    for i, a in enumerate(records):
        half.append(cos(a["half_a"], a["half_b"]))
        for j, b in enumerate(records):
            if j <= i:
                continue
            sim = cos(a["profile"], b["profile"])
            if a["spk"] == b["spk"]:
                same.append(sim)
            else:
                diff.append(sim)

    summary = {
        "n_records": len(records),
        "speakers": speakers,
        "same_speaker_cos_mean": float(np.mean(same)) if same else None,
        "same_speaker_cos_std": float(np.std(same)) if same else None,
        "n_same_pairs": len(same),
        "diff_speaker_cos_mean": float(np.mean(diff)) if diff else None,
        "diff_speaker_cos_std": float(np.std(diff)) if diff else None,
        "n_diff_pairs": len(diff),
        "within_utt_half_cos_mean": float(np.mean(half)) if half else None,
        "within_utt_half_cos_std": float(np.std(half)) if half else None,
        "mean_match_sisdr": float(np.mean([r["si_sdr"] for r in records])),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # plot distributions + example spectra
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].hist(same, bins=15, alpha=0.7, label=f"same spk (n={len(same)})", color="C0")
    axes[0].hist(diff, bins=15, alpha=0.7, label=f"diff spk (n={len(diff)})", color="C1")
    axes[0].axvline(np.mean(same), color="C0", ls="--", lw=1.5)
    axes[0].axvline(np.mean(diff), color="C1", ls="--", lw=1.5)
    axes[0].axvline(np.mean(half), color="C2", ls=":", lw=1.5, label=f"half/half mean={np.mean(half):.2f}")
    axes[0].set_xlabel("cosine similarity of time-avg |H|(f)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Do filters look alike for the same speaker?")
    axes[0].legend(fontsize=8)

    # mean spectrum per speaker
    for spk in speakers:
        profiles = np.stack([r["profile"] for r in records if r["spk"] == spk], 0)
        mu, sd = profiles.mean(0), profiles.std(0)
        f = np.arange(len(mu))
        axes[1].plot(f, mu, label=spk)
        axes[1].fill_between(f, mu - sd, mu + sd, alpha=0.15)
    axes[1].set_xlabel("frequency bin")
    axes[1].set_ylabel("mean |H_center|(f)")
    axes[1].set_title("Average filter spectrum per speaker (±1 std)")
    axes[1].legend(fontsize=8)

    fig_path = out_dir / "speaker_filter_similarity.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # save numeric
    serializable = []
    for r in records:
        serializable.append(
            {
                "spk": r["spk"],
                "key": r["key"],
                "interferer": r["interferer"],
                "est_idx": r["est_idx"],
                "si_sdr": r["si_sdr"],
                "profile": r["profile"].tolist(),
            }
        )
    with (out_dir / "records.json").open("w") as f:
        json.dump({"summary": summary, "records": serializable}, f, indent=2)
    print("Wrote", fig_path)
    print("Wrote", out_dir / "records.json")


if __name__ == "__main__":
    main()
