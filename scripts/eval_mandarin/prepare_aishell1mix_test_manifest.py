#!/usr/bin/env python3
"""Build an 8 kHz JSONL manifest for Aishell1Mix mix_clean test (cpCER + SI-SDR).

Reads AISHELL-1 transcripts and Aishell1Mix generation_info / wav16k trees,
resamples mixtures and stems to 8 kHz, and writes a scorer-compatible manifest.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

SPK_RE = re.compile(r"(BAC009S\d{4})")
DEFAULT_AISHELL1_TX = Path("/data/mino/AISHELL-1/data_aishell/transcript/aishell_transcript_v0.8.txt")
DEFAULT_MIX_ROOT = Path("/data/mino/Aishell1Mix/aishell1mix")


def load_transcripts(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt_id, *toks = line.split()
            out[utt_id] = "".join(toks)
    return out


def resample_to_8k(src: Path, dst: Path) -> Tuple[int, float]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        info = sf.info(str(dst))
        return int(info.frames), float(info.samplerate)
    wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if int(sr) != 8000:
        wav = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=int(sr), target_sr=8000)
    sf.write(str(dst), wav, 8000)
    return len(wav), 8000.0


def _job(args: Tuple[str, Path, Path, int, Dict[str, str]]) -> Dict:
    mixture_id, mix_src, out_root, n_spk, transcripts = args
    mix_dst = out_root / "mix_clean" / f"{mixture_id}.wav"
    n_samples, _ = resample_to_8k(mix_src, mix_dst)
    sources = []
    utt_ids = mixture_id.split("_")
    src_root = mix_src.parent.parent
    for i in range(1, n_spk + 1):
        src = src_root / f"s{i}" / f"{mixture_id}.wav"
        dst = out_root / f"s{i}" / f"{mixture_id}.wav"
        resample_to_8k(src, dst)
        utt_id = utt_ids[i - 1] if i - 1 < len(utt_ids) else utt_ids[0]
        text = transcripts.get(utt_id)
        if text is None:
            raise KeyError(f"Missing transcript for {utt_id} (mixture {mixture_id})")
        spk_m = SPK_RE.search(utt_id)
        sources.append(
            {
                "audio_path": str(dst.resolve()),
                "text": text,
                "speaker": spk_m.group(1) if spk_m else utt_id,
                "utt_id": utt_id,
                "source_index": i,
            }
        )
    return {
        "dataset": f"aishell1mix-{n_spk}mix-8k-max",
        "sample_id": mixture_id,
        "split": "test",
        "num_speakers": n_spk,
        "mix_path": str(mix_dst.resolve()),
        "sources": sources,
        "sample_rate": 8000,
        "num_samples": int(n_samples),
        "duration_s": float(n_samples) / 8000.0,
        "length_mode": "max",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_spk", type=int, default=1)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--mix_root", type=Path, default=DEFAULT_MIX_ROOT)
    parser.add_argument("--transcripts", type=Path, default=DEFAULT_AISHELL1_TX)
    parser.add_argument(
        "--out_root",
        type=Path,
        default=None,
        help="Where to write 8 kHz wavs + manifests (default: data-bin-mandarin/aishell1mix-{n}mix-8k-max-test)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite_manifest", action="store_true")
    args = parser.parse_args()

    n = args.n_spk
    src_root = args.mix_root / f"Aishell1Mix{n}" / "wav16k" / "max" / args.split
    gen_info = src_root / "generation_info_mix_clean.jsonl"
    mix_dir = src_root / "mix_clean"
    if not mix_dir.is_dir():
        raise FileNotFoundError(mix_dir)

    out_root = args.out_root
    if out_root is None:
        out_root = Path("data-bin-mandarin") / f"aishell1mix-{n}mix-8k-max-{args.split}"
    wav_root = out_root / "wav" / "wav8k" / "max" / args.split
    man_dir = out_root / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = man_dir / f"{args.split}.jsonl"
    if manifest_path.exists() and not args.overwrite_manifest and args.limit is None:
        n_lines = sum(1 for _ in manifest_path.open("r", encoding="utf-8"))
        print(f"Manifest exists ({n_lines} rows): {manifest_path} (use --overwrite_manifest to rebuild)")
        return

    transcripts = load_transcripts(args.transcripts)
    print(f"Loaded {len(transcripts)} AISHELL-1 transcripts from {args.transcripts}")

    jobs: List[Tuple] = []
    if gen_info.exists():
        with gen_info.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                mid = row["mixture_id"]
                mix_src = mix_dir / f"{mid}.wav"
                if not mix_src.exists():
                    raise FileNotFoundError(mix_src)
                jobs.append((mid, mix_src, wav_root, n, transcripts))
                if args.limit is not None and len(jobs) >= args.limit:
                    break
    else:
        # Fallback when generation_info_mix_clean.jsonl is absent (e.g. Mix2/3):
        # mixture_id is underscore-joined AISHELL utt ids (no '_' inside utt id).
        print(f"[warn] {gen_info} missing; listing {mix_dir}")
        mids = sorted(p.stem for p in mix_dir.glob("*.wav"))
        if args.limit is not None:
            mids = mids[: args.limit]
        for mid in mids:
            jobs.append((mid, mix_dir / f"{mid}.wav", wav_root, n, transcripts))

    print(f"Preparing {len(jobs)} {n}mix/{args.split} clips -> {out_root}")
    rows: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_job, job) for job in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="resample"):
            rows.append(fut.result())

    rows.sort(key=lambda r: r["sample_id"])
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows -> {manifest_path}")


if __name__ == "__main__":
    main()
