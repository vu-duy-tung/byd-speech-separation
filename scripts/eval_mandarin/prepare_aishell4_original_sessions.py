#!/usr/bin/env python3
"""Prepare session-level AISHELL-4 original-test manifests for CSS eval.

Unlike activity/n-mix clip packing, this keeps each official test meeting as one
sample: mono 8 kHz mix + per-speaker full-session TextGrid transcripts.

Output::

  <out_root>/
    wav8k/<session_id>/mix.wav
    manifests/test_sessions.jsonl
    summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CJK_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002a6df\U0002a700-\U0002b73f"
    r"\U0002b740-\U0002b81f\U0002b820-\U0002ceaf"
    r"\U0002ceb0-\U0002ebef]"
)


@dataclass(frozen=True)
class Interval:
    speaker: str
    start: float
    end: float
    text: str


def normalize_zh_text(text: str) -> str:
    text = re.sub(r"<[^>]*>", "", str(text))
    text = re.sub(r"&[^;]+;", "", text)
    chars: List[str] = []
    for ch in text:
        if CJK_RE.fullmatch(ch):
            chars.append(ch)
        elif ch.isascii() and ch.isalnum():
            chars.append(ch.lower())
    return "".join(chars)


def parse_textgrid(path: Path) -> List[Interval]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    intervals: List[Interval] = []
    speaker: Optional[str] = None
    xmin: Optional[float] = None
    xmax: Optional[float] = None
    in_interval = False

    name_re = re.compile(r'^\s*name\s*=\s*"(.*)"\s*$')
    xmin_re = re.compile(r"^\s*xmin\s*=\s*([-+eE0-9.]+)\s*$")
    xmax_re = re.compile(r"^\s*xmax\s*=\s*([-+eE0-9.]+)\s*$")
    text_re = re.compile(r'^\s*text\s*=\s*"(.*)"\s*$')

    for line in raw.splitlines():
        m = name_re.match(line)
        if m:
            speaker = m.group(1).strip()
            in_interval = False
            xmin = xmax = None
            continue
        if speaker is None:
            continue
        if "intervals [" in line:
            in_interval = True
            xmin = xmax = None
            continue
        if not in_interval:
            continue
        m = xmin_re.match(line)
        if m:
            xmin = float(m.group(1))
            continue
        m = xmax_re.match(line)
        if m:
            xmax = float(m.group(1))
            continue
        m = text_re.match(line)
        if m and xmin is not None and xmax is not None:
            text = m.group(1).replace('""', '"')
            if text.strip():
                intervals.append(
                    Interval(speaker=speaker, start=float(xmin), end=float(xmax), text=text)
                )
            xmin = xmax = None
    return intervals


def find_audio(session_id: str, wav_dir: Path) -> Path:
    for ext in (".flac", ".wav", ".WAV", ".FLAC"):
        candidate = wav_dir / f"{session_id}{ext}"
        if candidate.exists():
            return candidate
    matches = list(wav_dir.glob(f"{session_id}.*"))
    if not matches:
        raise FileNotFoundError(f"No audio for session {session_id} under {wav_dir}")
    return matches[0]


def load_mono_mix(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mix = audio.mean(axis=1)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1.0:
        mix = mix / peak
    elif peak > 0.95:
        mix = mix * (0.95 / peak)
    return np.asarray(mix, dtype=np.float32), int(sr)


def resample_audio(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(wav, dtype=np.float32)
    g = gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    return np.asarray(resample_poly(wav, up, down), dtype=np.float32)


def speaker_texts(intervals: List[Interval]) -> Dict[str, str]:
    by_spk: Dict[str, List[Interval]] = defaultdict(list)
    for iv in intervals:
        by_spk[iv.speaker].append(iv)
    out: Dict[str, str] = {}
    for spk, ivs in by_spk.items():
        ivs = sorted(ivs, key=lambda x: (x.start, x.end))
        out[spk] = "".join(iv.text for iv in ivs)
    return out


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aishell4_test", type=Path, default=Path("/data/mino/AISHELL-4/test"))
    parser.add_argument(
        "--out_root",
        type=Path,
        default=Path("data-bin-mandarin/aishell4-original/sessions_8k"),
    )
    parser.add_argument("--target_sr", type=int, default=8000)
    parser.add_argument("--limit_sessions", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    test_root = args.aishell4_test.resolve()
    tg_dir = test_root / "TextGrid"
    wav_dir = test_root / "wav"
    if not tg_dir.is_dir() or not wav_dir.is_dir():
        raise SystemExit(f"Expected TextGrid/ and wav/ under {test_root}")

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    textgrids = sorted(tg_dir.glob("*.TextGrid"))
    if args.limit_sessions is not None:
        textgrids = textgrids[: args.limit_sessions]
    if not textgrids:
        raise SystemExit(f"No TextGrid files under {tg_dir}")

    rows: List[Dict] = []
    for i, tg in enumerate(textgrids, start=1):
        session_id = tg.stem
        try:
            intervals = parse_textgrid(tg)
            texts = speaker_texts(intervals)
            texts_norm = {spk: normalize_zh_text(t) for spk, t in texts.items()}
            speakers = sorted(spk for spk, t in texts_norm.items() if t)
            if not speakers:
                print(f"[warn] {session_id}: no usable transcripts", file=sys.stderr)
                continue

            audio_path = find_audio(session_id, wav_dir)
            mix, sr = load_mono_mix(audio_path)
            wav8k = resample_audio(mix, sr, args.target_sr)
            peak = float(np.max(np.abs(wav8k))) if wav8k.size else 0.0
            if peak > 0.95:
                wav8k = wav8k * (0.95 / peak)

            out_dir = out_root / "wav8k" / session_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mix = out_dir / "mix.wav"
            if args.overwrite or not out_mix.exists():
                sf.write(str(out_mix), wav8k, args.target_sr)

            duration_s = len(wav8k) / float(args.target_sr)
            sources = [
                {
                    "speaker": spk,
                    "text": texts_norm[spk],
                    "text_raw": texts[spk],
                    # Placeholder for schema; SI-SDR is not scored on AISHELL-4.
                    "audio_path": str(out_mix),
                }
                for spk in speakers
            ]
            rows.append(
                {
                    "dataset": "aishell4-original-sessions-8k",
                    "sample_id": session_id,
                    "session_id": session_id,
                    "split": "test",
                    "room_split": "test",
                    "num_speakers": len(speakers),
                    "duration_s": round(duration_s, 4),
                    "sample_rate": args.target_sr,
                    "mix_path": str(out_mix),
                    "source_audio_path": str(audio_path),
                    "speakers": speakers,
                    "sources": sources,
                    "texts": {spk: texts[spk] for spk in speakers},
                    "texts_norm": {spk: texts_norm[spk] for spk in speakers},
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {session_id}: {exc}", file=sys.stderr)
            continue
        if i % 5 == 0 or i == len(textgrids):
            print(f"[{i}/{len(textgrids)}] sessions prepared; kept={len(rows)}")

    rows = sorted(rows, key=lambda r: r["sample_id"])
    write_jsonl(out_root / "manifests" / "test_sessions.jsonl", rows)
    summary = {
        "aishell4_test": str(test_root),
        "out_root": str(out_root),
        "target_sr": args.target_sr,
        "n_sessions": len(rows),
        "n_by_speakers": {
            str(n): sum(1 for r in rows if r["num_speakers"] == n)
            for n in sorted({r["num_speakers"] for r in rows})
        },
        "total_duration_s": round(sum(r["duration_s"] for r in rows), 2),
        "note": (
            "One row per official AISHELL-4 test session. Use CSS sliding-window "
            "separation (infer_separate_css.py); score CER only."
        ),
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
