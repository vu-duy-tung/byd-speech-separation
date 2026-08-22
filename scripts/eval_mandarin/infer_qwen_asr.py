#!/usr/bin/env python3
"""Run Qwen3-ASR on separated estimates and write scorer hypotheses.

Requires ``qwen-asr`` (and transformers). Prefer an ASR-capable env, e.g.:

  ASR_PYTHON=/data/mino/anaconda3/envs/lite-multispeaker-separation/bin/python
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from qwen_asr import Qwen3ASRModel


def _default_qwen3_asr_model() -> str:
    hub_roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
        "/data/mino/BYD/cache/lite-multispeaker-separation/huggingface/hub",
        "/mnt/nas/sdb1/BYD/.cache/huggingface/hub",
        "/mnt/nas/sdb1/BYD/cache/lite-multispeaker-separation/huggingface/hub",
        str(Path.home() / ".cache/huggingface/hub"),
    ]
    seen: set[str] = set()
    for hub_root in hub_roots:
        if not hub_root:
            continue
        snap_root = Path(hub_root) / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots"
        if not snap_root.is_dir():
            continue
        snaps = sorted((p for p in snap_root.iterdir() if p.is_dir()), reverse=True)
        for snap in snaps:
            key = str(snap.resolve()) if snap.exists() else str(snap)
            if key in seen:
                continue
            seen.add(key)
            if (snap / "config.json").exists():
                return str(snap)
    return "Qwen/Qwen3-ASR-0.6B"


DEFAULT_QWEN3_ASR_06B = _default_qwen3_asr_model()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_sources(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = row.get("sources")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{row.get('sample_id')}: missing sources")
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            out.append(
                {
                    "speaker": str(item.get("speaker", f"spk_{idx}")),
                    "reference_text": str(item.get("text", "")),
                }
            )
        else:
            out.append({"speaker": f"spk_{idx}", "reference_text": ""})
    return out


def resolve_estimate(est_dir: Path, sample_id: str, src: int, pattern: Optional[str]) -> Path:
    if pattern:
        path = est_dir / pattern.format(sample_id=sample_id, src=src)
        if path.exists():
            return path
        raise FileNotFoundError(path)
    candidates = [
        est_dir / sample_id / f"s{src}.wav",
        est_dir / sample_id / f"source{src}.wav",
        est_dir / sample_id / f"est{src}.wav",
        est_dir / f"{sample_id}_s{src}.wav",
        est_dir / f"{sample_id}_source{src}.wav",
        est_dir / f"{sample_id}_est{src}.wav",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Estimate not found for sample_id={sample_id!r}, source={src}")


def discover_num_streams(est_dir: Path, sample_id: str) -> int:
    sample_out = est_dir / sample_id
    if not sample_out.is_dir():
        return 0
    n = 0
    while (sample_out / f"s{n + 1}.wav").exists():
        n += 1
    return n


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def chunk_audio_paths(
    audio_path: Path,
    chunk_s: float,
    work_dir: Path,
) -> List[Path]:
    """Split a long wav into temporary chunk files for ASR."""
    if chunk_s <= 0:
        return [audio_path]
    wav, sr = load_wav_mono(audio_path)
    chunk_n = max(1, int(round(chunk_s * sr)))
    if len(wav) <= chunk_n:
        return [audio_path]
    import soundfile as sf

    work_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for i, start in enumerate(range(0, len(wav), chunk_n)):
        part = wav[start : start + chunk_n]
        if part.size == 0:
            continue
        out = work_dir / f"{audio_path.stem}_chunk{i:04d}.wav"
        sf.write(str(out), part, sr)
        paths.append(out)
    return paths or [audio_path]


def result_text(result: Any) -> str:
    if hasattr(result, "text"):
        return str(result.text)
    if isinstance(result, dict):
        return str(result.get("text", ""))
    return str(result)


def result_language(result: Any) -> Optional[str]:
    if hasattr(result, "language"):
        value = getattr(result, "language")
        return str(value) if value is not None else None
    if isinstance(result, dict) and result.get("language") is not None:
        return str(result.get("language"))
    return None


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3-ASR on separated estimates.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--est_dir", required=True)
    parser.add_argument("--hyp_jsonl", required=True)
    parser.add_argument("--latency_jsonl", required=True)
    parser.add_argument("--est_pattern", default=None)
    parser.add_argument("--model", default=DEFAULT_QWEN3_ASR_06B)
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--num_streams",
        type=int,
        default=None,
        help="If set, ASR s1..sN estimates (CSS). Default: len(manifest sources).",
    )
    parser.add_argument(
        "--chunk_s",
        type=float,
        default=0.0,
        help="If >0, split each estimate into this many seconds before ASR and concatenate texts.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    rows = read_jsonl(Path(args.manifest))
    if args.limit is not None:
        rows = rows[: args.limit]

    tasks: List[Dict[str, Any]] = []
    est_dir = Path(args.est_dir)
    chunk_root = Path(args.hyp_jsonl).parent / "_asr_chunks" / Path(args.hyp_jsonl).stem
    if args.chunk_s > 0 and chunk_root.exists():
        shutil.rmtree(chunk_root)

    for row in rows:
        sample_id = str(row["sample_id"])
        sources = extract_sources(row)
        n_streams = args.num_streams
        if n_streams is None:
            discovered = discover_num_streams(est_dir, sample_id)
            n_streams = discovered if discovered > 0 else len(sources)
        for src_idx in range(1, int(n_streams) + 1):
            path = resolve_estimate(est_dir, sample_id, src_idx, args.est_pattern)
            ref = ""
            speaker = f"stream_{src_idx}"
            if src_idx <= len(sources):
                ref = sources[src_idx - 1]["reference_text"]
                speaker = sources[src_idx - 1]["speaker"]
            chunk_paths = chunk_audio_paths(
                Path(path),
                chunk_s=float(args.chunk_s),
                work_dir=chunk_root / sample_id / f"s{src_idx}",
            )
            tasks.append(
                {
                    "sample_id": sample_id,
                    "src_idx": src_idx,
                    "speaker": speaker,
                    "reference_text": ref,
                    "audio_paths": [str(p) for p in chunk_paths],
                    "audio_path": str(path),
                    "num_speakers": len(sources),
                    "num_streams": int(n_streams),
                    "media_s": row.get("duration_s"),
                }
            )

    device = resolve_device(args.device)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    load_start = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    load_s = time.perf_counter() - load_start

    hyp_by_sample: Dict[str, List[Dict[str, str]]] = {}
    latency_rows: List[Dict[str, Any]] = []
    processed = 0
    infer_start = time.perf_counter()
    # Flatten to per-chunk jobs, then reassemble per stream.
    flat: List[Dict[str, Any]] = []
    for item in tasks:
        paths = item.get("audio_paths") or [item["audio_path"]]
        for chunk_i, path in enumerate(paths):
            flat.append({**item, "audio_path": path, "chunk_i": chunk_i, "n_chunks": len(paths)})

    texts_acc: Dict[Tuple[str, int], List[str]] = {}
    langs_acc: Dict[Tuple[str, int], str] = {}
    wall_acc: Dict[Tuple[str, int], float] = {}

    for batch in batched(flat, args.batch_size):
        audio_paths = [str(item["audio_path"]) for item in batch]
        batch_start = time.perf_counter()
        results = model.transcribe(
            audio=audio_paths,
            language=[args.language] * len(audio_paths),
        )
        batch_wall = time.perf_counter() - batch_start
        if len(results) != len(batch):
            raise RuntimeError(f"Qwen3-ASR returned {len(results)} results for batch of {len(batch)}")
        per_item_wall = batch_wall / max(1, len(batch))
        for item, result in zip(batch, results):
            key = (str(item["sample_id"]), int(item["src_idx"]))
            texts_acc.setdefault(key, []).append(result_text(result))
            langs_acc[key] = result_language(result) or args.language
            wall_acc[key] = wall_acc.get(key, 0.0) + per_item_wall

    for item in tasks:
        key = (str(item["sample_id"]), int(item["src_idx"]))
        text = "".join(texts_acc.get(key, []))
        language = langs_acc.get(key, args.language)
        wall_s = wall_acc.get(key, 0.0)
        hyp_by_sample.setdefault(item["sample_id"], []).append(
            {
                "speaker": item["speaker"],
                "text": text,
                "language": language,
                "src_idx": item["src_idx"],
            }
        )
        media_s = item.get("media_s")
        latency_rows.append(
            {
                "dataset": "mandarin-mix",
                "backend": "qwen3-asr-0.6b",
                "sample_id": item["sample_id"],
                "src_idx": item["src_idx"],
                "audio_path": item["audio_path"],
                "num_speakers": item["num_speakers"],
                "num_streams": item.get("num_streams"),
                "n_asr_chunks": len(item.get("audio_paths") or [item["audio_path"]]),
                "media_s": media_s,
                "wall_s": wall_s,
                "first_token_latency_s": wall_s,
                "first_token_latency_proxy": "full_estimate_qwen3_asr_wall_time",
                "rtf": wall_s / float(media_s) if isinstance(media_s, (int, float)) and media_s > 0 else None,
            }
        )
        processed += 1

    hyp_path = Path(args.hyp_jsonl)
    hyp_path.parent.mkdir(parents=True, exist_ok=True)
    with hyp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            sample_id = str(row["sample_id"])
            hypotheses = sorted(hyp_by_sample.get(sample_id, []), key=lambda item: int(item["src_idx"]))
            f.write(json.dumps({"sample_id": sample_id, "hypotheses": hypotheses}, ensure_ascii=False) + "\n")

    latency_path = Path(args.latency_jsonl)
    latency_path.parent.mkdir(parents=True, exist_ok=True)
    with latency_path.open("w", encoding="utf-8") as f:
        for row in latency_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "backend": "qwen3-asr-0.6b",
                "model": args.model,
                "device": device,
                "dtype": str(dtype),
                "num_manifest_rows": len(rows),
                "num_audio_estimates": len(tasks),
                "num_processed": processed,
                "load_s": load_s,
                "inference_s": time.perf_counter() - infer_start,
                "hyp_jsonl": str(hyp_path),
                "latency_jsonl": str(latency_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
