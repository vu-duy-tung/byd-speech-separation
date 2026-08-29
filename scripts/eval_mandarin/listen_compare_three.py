#!/usr/bin/env python3
"""Unknown-N listen compare: new Recorr FT vs old Recorr e7 vs SR-CorrNet.

Writes estimates under exp_local/listen_compare_newft/ and prints SI-SDR / pred-N.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]

MODELS = {
    "sr": {
        "cfg": REPO / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_clean_both.yaml",
        "ckpt": REPO / "sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_clean_both/model.pt",
    },
    "old_e7": {
        "cfg": REPO / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_v2.yaml",
        "ckpt": REPO
        / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_recorr_v2/scratch_weights/epoch.0007.pth",
    },
    "new": {
        "cfg": REPO / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_ver2_alimeeting_recorr_v2.yaml",
        "ckpt": REPO
        / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_ver2_alimeeting_recorr_v2/scratch_weights/best_model.pth",
    },
}

AISHELL = [
    ("2mix", "BAC009S0907W0411_BAC009S0767W0418"),
    ("3mix", "BAC009S0903W0297_BAC009S0912W0204_BAC009S0770W0276"),
    ("4mix", "BAC009S0767W0178_BAC009S0912W0323_BAC009S0768W0200_BAC009S0907W0182"),
    ("5mix", "BAC009S0767W0341_BAC009S0912W0323_BAC009S0902W0148_BAC009S0901W0454_BAC009S0770W0231"),
]
ALIMEETING = [
    ("2mix", "R8003_M8001_00149620_00156960"),
    ("3mix", "R8007_M8010_01222370_01234140"),
    ("4mix", "R8007_M8010_00776860_00787190"),
]


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = est.astype(np.float64) - np.mean(est)
    ref = ref.astype(np.float64) - np.mean(ref)
    proj = (np.sum(est * ref) / (np.sum(ref**2) + eps)) * ref
    noise = est - proj
    return float(10.0 * np.log10((np.sum(proj**2) + eps) / (np.sum(noise**2) + eps)))


def pit_sisdr(ests: List[np.ndarray], refs: List[np.ndarray]) -> Tuple[float, int]:
    n = min(len(ests), len(refs))
    nlen = min([len(x) for x in ests[:n] + refs[:n]])
    ests = [e[:nlen] for e in ests[:n]]
    refs = [r[:nlen] for r in refs[:n]]
    best = -1e9
    for perm in itertools.permutations(range(len(ests)), n):
        score = float(np.mean([si_sdr(ests[perm[k]], refs[k]) for k in range(n)]))
        if score > best:
            best = score
    extra = max(0, len(ests) - len(refs))
    return best, extra


def load_mono(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(wav, "ndim", 1) == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def separate(model: Any, mix: np.ndarray) -> List[np.ndarray]:
    mix_t = torch.from_numpy(np.asarray(mix, dtype=np.float32))
    mix_std = float(mix_t.std().item()) + 1e-8
    out = []
    for wav in model.process_waveform(mix_t).get("waveforms") or []:
        arr = wav.detach().float().cpu().numpy().reshape(-1) * mix_std
        n = len(mix)
        arr = arr[:n] if len(arr) >= n else np.pad(arr, (0, n - len(arr)))
        out.append(np.asarray(arr, dtype=np.float32))
    return out


def pred_n(ests: List[np.ndarray], thr: float = 1e-6) -> int:
    return sum(1 for e in ests if float(np.max(np.abs(e))) > thr)


def load_separator(cfg: Path, ckpt: Path, device: str):
    from sr_corrnet import SSInference

    return SSInference.from_pretrained(config=str(cfg), checkpoint_path=str(ckpt), device=device)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:5")
    p.add_argument("--out", type=Path, default=REPO / "exp_local/listen_compare_newft")
    args = p.parse_args()
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    clips: List[Dict[str, Any]] = []
    for ntag, sid in AISHELL:
        d = REPO / "demo/recorrnet" / ntag / sid
        refs = sorted(d.glob("s*_ref.wav"))
        clips.append(
            {
                "set": "aishell1mix",
                "n_true": int(ntag[0]),
                "id": sid,
                "mix": d / "mix.wav",
                "refs": refs,
            }
        )
    for ntag, sid in ALIMEETING:
        d = REPO / "demo/recorrnet/alimeeting" / ntag / sid
        clips.append(
            {
                "set": "alimeeting",
                "n_true": int(ntag[0]),
                "id": sid,
                "mix": d / "mix.wav",
                "refs": [],
            }
        )

    rows = []
    models = {}
    for name, spec in MODELS.items():
        print(f"load {name}: {spec['ckpt'].name}", flush=True)
        models[name] = load_separator(spec["cfg"], spec["ckpt"], args.device)

    for clip in clips:
        mix, sr = load_mono(clip["mix"])
        refs = [load_mono(p)[0] for p in clip["refs"]]
        rec: Dict[str, Any] = {
            "set": clip["set"],
            "id": clip["id"],
            "n_true": clip["n_true"],
            "dur_s": round(len(mix) / sr, 2),
        }
        dest = out_root / clip["set"] / clip["id"]
        dest.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest / "mix.wav"), mix, sr)
        for i, ref in enumerate(refs, start=1):
            sf.write(str(dest / f"ref_s{i}.wav"), ref, sr)
        print(f"\n=== {clip['set']} {clip['id']} trueN={clip['n_true']} ===", flush=True)
        for name, model in models.items():
            ests = separate(model, mix)
            n_pred = pred_n(ests)
            rec[f"{name}_pred_n"] = n_pred
            rec[f"{name}_n_streams"] = len(ests)
            if refs:
                sisdr, extra = pit_sisdr(ests, refs)
                rec[f"{name}_sisdr"] = round(sisdr, 2)
                rec[f"{name}_extra"] = extra
            sub = dest / name
            sub.mkdir(exist_ok=True)
            for i, e in enumerate(ests, start=1):
                sf.write(str(sub / f"s{i}.wav"), e, sr)
            extra_s = f" SI-SDR={rec.get(f'{name}_sisdr', float('nan')):6.2f}" if refs else ""
            print(f"  {name:8s} predN={n_pred} (streams={len(ests)}){extra_s}", flush=True)
        rows.append(rec)

    summary = {"models": {k: {"cfg": str(v["cfg"]), "ckpt": str(v["ckpt"])} for k, v in MODELS.items()}, "clips": rows}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nWrote", out_root / "summary.json")


if __name__ == "__main__":
    main()
