#!/usr/bin/env python3
"""Infer BA-CorrNet best ckpt on Aishell1Mix 1–5mix_both test clips.

Moves existing ``demo/`` contents into ``demo/<archive>/``, then writes::

  demo/ba_corrnet_noise/{N}mix_noise/{utt_id}/
    mix.wav, noise.wav, s{k}_ref.wav, s{k}.wav, bg.wav, metrics.json
"""
from __future__ import annotations

import json
import math
import random
import shutil
from itertools import permutations
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    REPO_ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_ba.yaml"
)
CKPT = (
    REPO_ROOT
    / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_ba/"
    "scratch_weights/best_model.pth"
)
SCP_ROOT = REPO_ROOT / "data/scp/scp_aishell1mix_clean_both"
DEMO_ROOT = REPO_ROOT / "demo"
ARCHIVE_NAME = "archive_clean_both_ft"
OUT_NAME = "ba_corrnet_noise"
N_PER = 3
SEED = 0
MODEL_FS = 8000


def parse_scp(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open() as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                rows.append((parts[0], parts[1]))
    return rows


def fit_length(wav: np.ndarray, length: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) == length:
        return wav
    if len(wav) > length:
        return wav[:length]
    return np.pad(wav, (0, length - len(wav)))


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = est.astype(np.float64).reshape(-1)
    ref = ref.astype(np.float64).reshape(-1)
    n = min(len(est), len(ref))
    est, ref = est[:n], ref[:n]
    ref = ref - ref.mean()
    est = est - est.mean()
    dot = float(np.dot(est, ref))
    ref_energy = float(np.dot(ref, ref)) + eps
    scale = dot / ref_energy
    target = scale * ref
    noise = est - target
    return 10.0 * math.log10((float(np.dot(target, target)) + eps) / (float(np.dot(noise, noise)) + eps))


def best_pit_sisdr(ests: list[np.ndarray], refs: list[np.ndarray]) -> tuple[float, list[float], list[int]]:
    n = len(refs)
    best_mean, best_pair, best_perm = -1e9, [], list(range(n))
    for perm in permutations(range(n)):
        scores = [si_sdr(ests[i], refs[perm[i]]) for i in range(n)]
        mean = float(np.mean(scores))
        if mean > best_mean:
            best_mean, best_pair, best_perm = mean, scores, list(perm)
    return best_mean, best_pair, best_perm


def archive_existing_demo() -> Path:
    DEMO_ROOT.mkdir(parents=True, exist_ok=True)
    archive = DEMO_ROOT / ARCHIVE_NAME
    archive.mkdir(parents=True, exist_ok=True)
    moved = []
    for item in list(DEMO_ROOT.iterdir()):
        if item.name in {ARCHIVE_NAME, OUT_NAME}:
            continue
        dest = archive / item.name
        if dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        shutil.move(str(item), str(dest))
        moved.append(item.name)
    print(f"Archived into {archive}: {moved}")
    return archive


@torch.inference_mode()
def separate_with_bg(model, mix_8k: np.ndarray, n_spks: int):
    """Return speaker estimates + background residual (model-input scale)."""
    engine = model.engine
    device = model.device
    mix_t = torch.from_numpy(np.asarray(mix_8k, dtype=np.float32))
    if mix_t.dim() == 1:
        mix_t = mix_t.unsqueeze(0)  # (1, L)
    mix_std = float(mix_t.std().item()) + 1e-8
    mix_n = mix_t / mix_std
    stft = engine.stft(mix_n.to(device), cplx=True)  # (M, F, T)
    model_input = torch.cat([torch.real(stft), torch.imag(stft)], dim=0)
    out, _, pres = engine.model(model_input, n_spks=None)

    speakers = []
    for e in out:
        c = torch.complex(e[..., 0], e[..., 1])
        wav = engine.istft(c.squeeze(1), cplx=True, squeeze=True)
        speakers.append((wav.detach().float().cpu().numpy().reshape(-1) * mix_std).astype(np.float32))

    bg = None
    if pres is not None and pres.get("split_bg") is not None:
        bg_t = pres["split_bg"][0] if isinstance(pres["split_bg"], list) else pres["split_bg"]
        bg_c = torch.complex(bg_t[..., 0], bg_t[..., 1])
        bg_wav = engine.istft(bg_c.squeeze(1), cplx=True, squeeze=True)
        bg = (bg_wav.detach().float().cpu().numpy().reshape(-1) * mix_std).astype(np.float32)

    probs = None
    if pres is not None and "probs" in pres and len(pres["probs"]):
        probs = pres["probs"].detach().float().cpu().numpy().reshape(-1).tolist()
    return speakers, bg, mix_std, probs


def main() -> None:
    from sr_corrnet import SSInference

    archive_existing_demo()
    out_root = DEMO_ROOT / OUT_NAME
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    device = "cuda:2" if torch.cuda.is_available() else "cpu"
    # Prefer a free GPU if 2 is busy
    if device.startswith("cuda"):
        try:
            free = []
            for i in range(torch.cuda.device_count()):
                free.append((i, torch.cuda.mem_get_info(i)[0]))
            free.sort(key=lambda x: -x[1])
            device = f"cuda:{free[0][0]}"
        except Exception:
            pass
    print(f"Loading BA ckpt on {device}\n  config={CONFIG}\n  ckpt={CKPT}")
    model = SSInference.from_pretrained(
        config=str(CONFIG),
        checkpoint_path=str(CKPT),
        device=device,
    )

    rng = random.Random(SEED)
    index = {
        "checkpoint": str(CKPT),
        "config": str(CONFIG),
        "sample_rate": MODEL_FS,
        "n_per_condition": N_PER,
        "kind": "mix_both",
        "naming": {
            "mix.wav": "noisy mixture",
            "noise.wav": "WHAM noise target",
            "s{k}_ref.wav": "clean speaker reference",
            "s{k}.wav": "model speaker estimate",
            "bg.wav": "residual/background estimate",
        },
        "conditions": {},
    }

    for n_spks in range(1, 6):
        tag = f"{n_spks}mix_noise"
        mix_scp = SCP_ROOT / f"{n_spks}mix_both" / "tt_mix.scp"
        noise_scp = SCP_ROOT / f"{n_spks}mix_both" / "tt_n.scp"
        rows = parse_scp(mix_scp)
        noise_map = dict(parse_scp(noise_scp))
        picked = rng.sample(rows, min(N_PER, len(rows)))
        cond_meta = []

        for key, mix_path in picked:
            # Load at model rate (8 kHz) for fair metrics; also keep native for listening
            mix_16k, sr_orig = librosa.load(mix_path, sr=None, mono=True)
            mix_16k = np.asarray(mix_16k, dtype=np.float32)
            mix_8k = librosa.resample(mix_16k, orig_sr=sr_orig, target_sr=MODEL_FS)

            refs_8k = []
            for i in range(1, n_spks + 1):
                # speaker wavs share stem under s{i}/
                spk_path = Path(mix_path.replace("/mix_both/", f"/s{i}/"))
                if not spk_path.is_file():
                    # fallback via scp sibling
                    spk_scp = SCP_ROOT / f"{n_spks}mix_both" / f"tt_s{i}.scp"
                    spk_map = dict(parse_scp(spk_scp))
                    spk_path = Path(spk_map[key])
                ref, _ = librosa.load(str(spk_path), sr=MODEL_FS, mono=True)
                refs_8k.append(fit_length(np.asarray(ref, dtype=np.float32), len(mix_8k)))

            noise_8k = np.zeros_like(mix_8k)
            if key in noise_map:
                nwav, _ = librosa.load(noise_map[key], sr=MODEL_FS, mono=True)
                noise_8k = fit_length(np.asarray(nwav, dtype=np.float32), len(mix_8k))

            ests_8k, bg_8k, _, probs = separate_with_bg(model, mix_8k, n_spks)
            ests_8k = [fit_length(e, len(mix_8k)) for e in ests_8k]
            if len(ests_8k) > n_spks:
                ests_8k = ests_8k[:n_spks]
            while len(ests_8k) < n_spks:
                ests_8k.append(np.zeros_like(mix_8k))

            mean_sdr, pair_sdr, perm = best_pit_sisdr(ests_8k, refs_8k)
            mix_sdr = float(np.mean([si_sdr(mix_8k, r) for r in refs_8k]))
            bg_sdr = float(si_sdr(bg_8k, noise_8k)) if bg_8k is not None else None

            # Write 8 kHz listening set (matches previous demo convention)
            sample_dir = out_root / tag / key
            sample_dir.mkdir(parents=True, exist_ok=True)
            sf.write(sample_dir / "mix.wav", mix_8k, MODEL_FS)
            sf.write(sample_dir / "noise.wav", noise_8k, MODEL_FS)
            for i, ref in enumerate(refs_8k, start=1):
                sf.write(sample_dir / f"s{i}_ref.wav", ref, MODEL_FS)
            # Save estimates aligned to PIT perm so s{k} matches s{k}_ref
            for i in range(n_spks):
                # perm is est→ref mapping from best_pit: ests[i] matches refs[perm[i]]
                # Invert so file s{k} corresponds to ref k
                pass
            inv = [0] * n_spks
            for est_i, ref_i in enumerate(perm):
                inv[ref_i] = est_i
            for ref_i in range(n_spks):
                sf.write(sample_dir / f"s{ref_i + 1}.wav", ests_8k[inv[ref_i]], MODEL_FS)
            if bg_8k is not None:
                sf.write(sample_dir / "bg.wav", fit_length(bg_8k, len(mix_8k)), MODEL_FS)

            metrics = {
                "sample_id": key,
                "n_spk": n_spks,
                "kind": "mix_both",
                "mean_si_sdr": mean_sdr,
                "mix_si_sdr": mix_sdr,
                "si_sdri": mean_sdr - mix_sdr,
                "pair_si_sdr": pair_sdr,
                "perm_est_to_ref": perm,
                "bg_si_sdr_vs_noise": bg_sdr,
                "presence_probs": probs,
                "mix_path": mix_path,
            }
            with (sample_dir / "metrics.json").open("w") as f:
                json.dump(metrics, f, indent=2)
            cond_meta.append(metrics)
            print(
                f"[{tag}] {key}  SI-SDRi={metrics['si_sdri']:.2f} dB"
                + (f"  bgSI-SDR={bg_sdr:.2f}" if bg_sdr is not None else "")
            )

        index["conditions"][tag] = cond_meta

    with (out_root / "index.json").open("w") as f:
        json.dump(index, f, indent=2)

    (out_root / "README.md").write_text(
        "# BA-CorrNet noisy demos (Aishell1Mix 1–5 mix_both)\n\n"
        f"Checkpoint: `{CKPT.relative_to(REPO_ROOT)}`\n\n"
        f"{N_PER} random test clips per condition @ {MODEL_FS} Hz.\n\n"
        "Per sample:\n"
        "- `mix.wav` — noisy mixture\n"
        "- `noise.wav` — WHAM noise target\n"
        "- `s{{k}}_ref.wav` / `s{{k}}.wav` — clean ref / estimate (PIT-aligned)\n"
        "- `bg.wav` — residual/background estimate\n"
        "- `metrics.json` — SI-SDR summary\n\n"
        "Previous clean-both demos were moved to "
        f"`demo/{ARCHIVE_NAME}/`.\n"
    )
    print(f"Done -> {out_root}")


if __name__ == "__main__":
    main()
