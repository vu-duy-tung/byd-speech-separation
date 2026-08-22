#!/usr/bin/env python3
"""Separate mixtures from a Mandarin multi-speaker JSONL manifest with SR_CorrNet_SS.

Writes ``{out_dir}/{sample_id}/s{k}.wav`` and a separation latency JSONL
compatible with ``score_multispeaker.py``.

Example:
  .venv/bin/python scripts/eval_mandarin/infer_separate.py \\
    --manifest data-bin/aishell3-librimix-2mix-8k-max-bench30/manifests/test.jsonl \\
    --out_dir exp_local/aishell3_2mix/sr_corrnet_est \\
    --latency_jsonl runs_local/aishell3_2mix_sep_latency.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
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


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_num_speakers(row: Dict[str, Any]) -> int:
    sources = row.get("sources")
    if isinstance(sources, list) and sources:
        return len(sources)
    n = row.get("num_speakers")
    if isinstance(n, int) and n > 0:
        return n
    raise ValueError(f"{row.get('sample_id')}: cannot infer num_speakers")


def load_mono(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def fit_length(wav: np.ndarray, length: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) == length:
        return wav
    if len(wav) > length:
        return wav[:length]
    return np.pad(wav, (0, length - len(wav)))


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def load_separator(config: Path, checkpoint: Path, device: str):
    from sr_corrnet import SSInference

    return SSInference.from_pretrained(
        config=str(config),
        checkpoint_path=str(checkpoint),
        device=device,
    )


def separate_one(model: Any, mix: np.ndarray) -> List[np.ndarray]:
    mix_t = torch.from_numpy(np.asarray(mix, dtype=np.float32))
    mix_std = float(mix_t.std().item()) + 1e-8
    result = model.process_waveform(mix_t)
    waveforms = result.get("waveforms") or []
    estimates = []
    for wav in waveforms:
        arr = wav.detach().float().cpu().numpy().reshape(-1)
        # Undo SS std-normalization so levels roughly match the mixture.
        estimates.append(np.asarray(arr * mix_std, dtype=np.float32))
    # Keep the model streams as-is. Do not rank/drop by energy: that keeps
    # loud leaked copies and can discard a quiet real speaker.
    return [fit_length(est, len(mix)) for est in estimates]


def main() -> None:
    parser = argparse.ArgumentParser(description="SR_CorrNet_SS separation for Mandarin mix manifests.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--latency_jsonl", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run one dummy forward before timing (default: on).",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = load_separator(Path(args.config), Path(args.checkpoint), device)

    rows = read_jsonl(Path(args.manifest))
    if args.limit is not None:
        rows = rows[: args.limit]

    if args.warmup and rows:
        mix0, sr0 = load_mono(Path(str(rows[0]["mix_path"])))
        if sr0 != 8000:
            raise ValueError(f"Expected 8000 Hz mixture, got {sr0}")
        _ = separate_one(model, mix0)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latency_path = Path(args.latency_jsonl)
    latency_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    with latency_path.open("w", encoding="utf-8") as lat_f:
        for row in rows:
            sample_id = str(row["sample_id"])
            num_speakers = extract_num_speakers(row)
            sample_out = out_dir / sample_id
            existing = sorted(sample_out.glob("s*.wav"))

            if existing and not args.overwrite:
                skipped += 1
                mix, sr = load_mono(Path(str(row["mix_path"])))
                wall_s = 0.0
                first_output_s = 0.0
                n_out = len(existing)
            else:
                mix, sr = load_mono(Path(str(row["mix_path"])))
                if sr != 8000:
                    raise ValueError(
                        f"{sample_id}: expected 8000 Hz mixture, got {sr}. "
                        "Prepare 8 kHz eval audio (see data-bin / data-bin-mandarin)."
                    )
                sample_out.mkdir(parents=True, exist_ok=True)
                for old in sample_out.glob("s*.wav"):
                    old.unlink()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                start = time.perf_counter()
                estimates = separate_one(model, mix)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                first_output_s = time.perf_counter() - start
                dst_paths = [sample_out / f"s{i}.wav" for i in range(1, len(estimates) + 1)]
                for dst, est in zip(dst_paths, estimates):
                    sf.write(str(dst), est, sr)
                wall_s = time.perf_counter() - start
                n_out = len(estimates)
                processed += 1

            media_s = len(mix) / float(sr) if sr else None
            lat_f.write(
                json.dumps(
                    {
                        "dataset": row.get("dataset", "mandarin-mix"),
                        "baseline": "sr_corrnet_ss",
                        "sample_id": sample_id,
                        "num_speakers": num_speakers,
                        "pred_n_spks": n_out,
                        "n_spks_mode": "unknown",
                        "media_s": media_s,
                        "wall_s": wall_s,
                        "first_token_latency_s": first_output_s,
                        "first_token_latency_proxy": "first_estimated_source_ready_no_asr",
                        "rtf": wall_s / media_s if media_s else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(
        json.dumps(
            {
                "baseline": "sr_corrnet_ss",
                "config": str(args.config),
                "checkpoint": str(args.checkpoint),
                "n_spks_mode": "unknown",
                "device": device,
                "num_requested": len(rows),
                "num_processed": processed,
                "num_skipped_existing": skipped,
                "out_dir": str(out_dir),
                "latency_jsonl": str(latency_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
