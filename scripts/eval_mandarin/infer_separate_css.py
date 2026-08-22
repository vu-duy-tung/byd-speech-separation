#!/usr/bin/env python3
"""CSS (continuous) separation for long-form Mandarin session manifests.

Uses LibriCSS-style 2.4 s windows / 0.8 s hop with overlap stitching
(``css_separate.py``).  Writes ``{out_dir}/{sample_id}/s{k}.wav``.

Example:
  .venv/bin/python scripts/eval_mandarin/infer_separate_css.py \\
    --manifest data-bin-mandarin/aishell4-original/sessions_8k/manifests/test_sessions.jsonl \\
    --out_dir exp_local/aishell4-original-css/sr_corrnet_est \\
    --latency_jsonl runs_local/aishell4_original_css_sep_latency.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from css_separate import css_separate  # noqa: E402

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


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--latency_jsonl", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--max_n_spks",
        type=int,
        default=5,
        help="Continuous output stream slots (model capacity for var-2-5 = 5).",
    )
    parser.add_argument(
        "--presence_thres",
        type=float,
        default=0.5,
        help="Attractor presence threshold for unknown-N speaker count.",
    )
    parser.add_argument("--hist_s", type=float, default=1.2)
    parser.add_argument("--cur_s", type=float, default=0.8)
    parser.add_argument("--fut_s", type=float, default=0.4)
    parser.add_argument(
        "--stitch_metric",
        choices=["corr", "mse"],
        default="corr",
        help="Overlap assignment metric between adjacent CSS windows.",
    )
    parser.add_argument(
        "--silence_rel_energy",
        type=float,
        default=1e-3,
        help="Zero a stream in a window if energy < this fraction of the loudest stream.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    # Cap host threads — CSS window loop is GPU-bound; OpenMP oversubscription
    # (100+ threads × multi-GPU) was causing multi-hour RTFs.
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    model = load_separator(Path(args.config), Path(args.checkpoint), device)
    rows = read_jsonl(Path(args.manifest))
    if args.limit is not None:
        rows = rows[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latency_path = Path(args.latency_jsonl)
    latency_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    with latency_path.open("w", encoding="utf-8") as lat_f:
        for row_i, row in enumerate(rows, start=1):
            sample_id = str(row["sample_id"])
            sample_out = out_dir / sample_id
            dst_paths = [sample_out / f"s{i}.wav" for i in range(1, args.max_n_spks + 1)]

            if all(p.exists() for p in dst_paths) and not args.overwrite:
                skipped += 1
                mix, sr = load_mono(Path(str(row["mix_path"])))
                wall_s = 0.0
                first_output_s = 0.0
            else:
                mix, sr = load_mono(Path(str(row["mix_path"])))
                if sr != 8000:
                    raise ValueError(f"{sample_id}: expected 8000 Hz mixture, got {sr}")
                sample_out.mkdir(parents=True, exist_ok=True)
                print(
                    f"[css] {row_i}/{len(rows)} {sample_id} "
                    f"dur={len(mix)/sr:.1f}s max_streams={args.max_n_spks}",
                    flush=True,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                start = time.perf_counter()
                estimates = css_separate(
                    model,
                    mix,
                    sample_rate=sr,
                    max_n_spks=args.max_n_spks,
                    hist_s=args.hist_s,
                    cur_s=args.cur_s,
                    fut_s=args.fut_s,
                    stitch_metric=args.stitch_metric,
                    silence_rel_energy=args.silence_rel_energy,
                    presence_thres=args.presence_thres,
                    device=device,
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                first_output_s = time.perf_counter() - start
                for dst, est in zip(dst_paths, estimates):
                    sf.write(str(dst), est, sr)
                wall_s = time.perf_counter() - start
                processed += 1

            media_s = len(mix) / float(sr) if sr else None
            lat_f.write(
                json.dumps(
                    {
                        "dataset": row.get("dataset", "aishell4-original"),
                        "baseline": "sr_corrnet_ss_css",
                        "sample_id": sample_id,
                        "num_speakers": row.get("num_speakers"),
                        "n_spks_mode": "unknown",
                        "max_n_spks": args.max_n_spks,
                        "css": {
                            "hist_s": args.hist_s,
                            "cur_s": args.cur_s,
                            "fut_s": args.fut_s,
                        },
                        "media_s": media_s,
                        "wall_s": wall_s,
                        "first_token_latency_s": first_output_s,
                        "first_token_latency_proxy": "css_estimated_sources_ready_no_asr",
                        "rtf": wall_s / media_s if media_s else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            lat_f.flush()

    print(
        json.dumps(
            {
                "baseline": "sr_corrnet_ss_css",
                "config": str(args.config),
                "checkpoint": str(args.checkpoint),
                "n_spks_mode": "unknown",
                "max_n_spks": args.max_n_spks,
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
