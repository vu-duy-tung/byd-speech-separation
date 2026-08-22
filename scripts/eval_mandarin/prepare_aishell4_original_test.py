#!/usr/bin/env python3
"""Prepare 8 kHz eval manifests from the original AISHELL-4 test set.

Unlike ``aishell4-overlap`` (high-overlap clusters only), this covers contiguous
speech activity on ``/data/mino/AISHELL-4/test`` using TextGrid timings:

  1. Parse nonempty per-speaker TextGrid intervals (exact utterance texts).
  2. Merge into activity windows when gaps <= ``--merge_gap_s``.
  3. Pack whole utterances into clips of at most ``--max_clip_s`` (no mid-utterance
     text cutting; overlapping utterances stay in the same clip).
  4. Export mono 8 kHz mixes + JSONL manifests grouped by active speaker count.

Output::

  <out_root>/
    wav8k/<sample_id>/mix.wav
    manifests/test_{1..7}mix.jsonl
    manifests/test_all.jsonl
    summary.json

CER-only evaluation: AISHELL-4 has no clean per-speaker stems.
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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Clip:
    start: float
    end: float
    intervals: List[Interval]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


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


def multi_speaker_overlap_duration(intervals: Sequence[Interval], start: float, end: float) -> float:
    events: List[Tuple[float, int]] = []
    for iv in intervals:
        lo, hi = max(iv.start, start), min(iv.end, end)
        if hi > lo:
            events.append((lo, +1))
            events.append((hi, -1))
    if not events:
        return 0.0
    events.sort(key=lambda x: (x[0], -x[1]))
    active = 0
    prev = events[0][0]
    total = 0.0
    for t, delta in events:
        if t > prev and active >= 2:
            total += t - prev
        active += delta
        prev = t
    return total


def activity_windows(intervals: Sequence[Interval], merge_gap_s: float) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    items = sorted(intervals, key=lambda x: (x.start, x.end))
    windows: List[Tuple[float, float]] = []
    cs, ce = items[0].start, items[0].end
    for iv in items[1:]:
        if iv.start - ce <= merge_gap_s:
            ce = max(ce, iv.end)
        else:
            windows.append((cs, ce))
            cs, ce = iv.start, iv.end
    windows.append((cs, ce))
    return windows


def pack_clips(
    intervals: Sequence[Interval],
    merge_gap_s: float,
    min_clip_s: float,
    max_clip_s: float,
) -> List[Clip]:
    """Pack whole utterances into activity clips without mid-utterance cuts."""
    clips: List[Clip] = []
    for ws, we in activity_windows(intervals, merge_gap_s=merge_gap_s):
        region = [
            iv
            for iv in intervals
            if min(iv.end, we) - max(iv.start, ws) > 0
        ]
        if not region:
            continue
        uniq: Dict[Tuple[str, float, float, str], Interval] = {}
        for iv in region:
            uniq[(iv.speaker, iv.start, iv.end, iv.text)] = iv
        region = sorted(uniq.values(), key=lambda x: (x.start, x.end, x.speaker))

        pack: List[Interval] = []
        p_start: Optional[float] = None
        p_end: Optional[float] = None

        def flush() -> None:
            nonlocal pack, p_start, p_end
            if pack and p_start is not None and p_end is not None:
                dur = p_end - p_start
                if dur >= min_clip_s:
                    clips.append(
                        Clip(
                            start=p_start,
                            end=p_end,
                            intervals=sorted(pack, key=lambda x: (x.start, x.end, x.speaker)),
                        )
                    )
            pack = []
            p_start = p_end = None

        for iv in region:
            if not pack:
                pack = [iv]
                p_start, p_end = iv.start, iv.end
                continue
            assert p_start is not None and p_end is not None
            overlaps = iv.start < p_end - 1e-6
            new_end = max(p_end, iv.end)
            new_dur = new_end - p_start
            if overlaps or new_dur <= max_clip_s:
                pack.append(iv)
                p_end = new_end
            else:
                flush()
                pack = [iv]
                p_start, p_end = iv.start, iv.end
        flush()
    return clips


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


def speaker_texts(intervals: Sequence[Interval]) -> Dict[str, str]:
    by_spk: Dict[str, List[Interval]] = defaultdict(list)
    for iv in intervals:
        by_spk[iv.speaker].append(iv)
    out: Dict[str, str] = {}
    for spk, ivs in by_spk.items():
        ivs = sorted(ivs, key=lambda x: (x.start, x.end))
        out[spk] = "".join(iv.text for iv in ivs)
    return out


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def process_session(
    session_id: str,
    textgrid: Path,
    wav_dir: Path,
    out_root: Path,
    merge_gap_s: float,
    min_clip_s: float,
    max_clip_s: float,
    target_sr: int,
    overwrite: bool,
) -> List[Dict]:
    intervals = parse_textgrid(textgrid)
    clips = pack_clips(
        intervals,
        merge_gap_s=merge_gap_s,
        min_clip_s=min_clip_s,
        max_clip_s=max_clip_s,
    )
    if not clips:
        return []

    audio_path = find_audio(session_id, wav_dir)
    mix, sr = load_mono_mix(audio_path)
    rows: List[Dict] = []

    for clip in clips:
        texts = speaker_texts(clip.intervals)
        texts_norm = {spk: normalize_zh_text(t) for spk, t in texts.items()}
        # Drop speakers whose normalized text is empty (markup-only intervals).
        speakers = sorted(spk for spk, t in texts_norm.items() if t)
        if not speakers:
            continue
        kept = [iv for iv in clip.intervals if normalize_zh_text(iv.text)]
        if not kept:
            continue
        start = min(iv.start for iv in kept)
        end = max(iv.end for iv in kept)
        dur = end - start
        if dur < min_clip_s:
            continue

        start_ms = int(round(start * 1000))
        end_ms = int(round(end * 1000))
        sample_id = f"{session_id}_{start_ms:08d}_{end_ms:08d}"
        out_dir = out_root / "wav8k" / sample_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mix = out_dir / "mix.wav"

        i0 = max(0, int(round(start * sr)))
        i1 = min(len(mix), int(round(end * sr)))
        if i1 <= i0:
            continue
        if overwrite or not out_mix.exists():
            clip_wav = mix[i0:i1]
            wav8k = resample_audio(clip_wav, sr, target_sr)
            peak = float(np.max(np.abs(wav8k))) if wav8k.size else 0.0
            if peak > 0.95:
                wav8k = wav8k * (0.95 / peak)
            sf.write(str(out_mix), wav8k, target_sr)

        total_ov = multi_speaker_overlap_duration(kept, start, end)
        sources = [
            {
                "speaker": spk,
                "text": texts_norm[spk],
                "text_raw": texts[spk],
                "audio_path": str(out_mix),
            }
            for spk in speakers
        ]
        rows.append(
            {
                "dataset": "aishell4-original-eval8k",
                "sample_id": sample_id,
                "split": "test",
                "room_split": "test",
                "session_id": session_id,
                "num_speakers": len(speakers),
                "duration_s": round(dur, 4),
                "clip_start_s": round(start, 4),
                "clip_end_s": round(end, 4),
                "total_overlap_s": round(total_ov, 4),
                "overlap_ratio": round(total_ov / max(dur, 1e-8), 4),
                "sample_rate": target_sr,
                "mix_path": str(out_mix),
                "source_audio_path": str(audio_path),
                "speakers": speakers,
                "sources": sources,
                "texts": {spk: texts[spk] for spk in speakers},
                "texts_norm": {spk: texts_norm[spk] for spk in speakers},
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--aishell4_test",
        type=Path,
        default=Path("/data/mino/AISHELL-4/test"),
        help="Original AISHELL-4 test directory (wav/ + TextGrid/).",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=Path("data-bin-mandarin/aishell4-original/eval_8k"),
    )
    parser.add_argument("--merge_gap_s", type=float, default=0.5)
    parser.add_argument("--min_clip_s", type=float, default=1.0)
    parser.add_argument("--max_clip_s", type=float, default=30.0)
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

    all_rows: List[Dict] = []
    by_n: Dict[int, List[Dict]] = defaultdict(list)
    n_sessions_with_clips = 0

    for i, tg in enumerate(textgrids, start=1):
        session_id = tg.stem
        try:
            rows = process_session(
                session_id=session_id,
                textgrid=tg,
                wav_dir=wav_dir,
                out_root=out_root,
                merge_gap_s=args.merge_gap_s,
                min_clip_s=args.min_clip_s,
                max_clip_s=args.max_clip_s,
                target_sr=args.target_sr,
                overwrite=args.overwrite,
            )
        except Exception as exc:  # noqa: BLE001 - keep going over corpus
            print(f"[warn] {session_id}: {exc}", file=sys.stderr)
            continue
        if rows:
            n_sessions_with_clips += 1
            all_rows.extend(rows)
            for row in rows:
                by_n[int(row["num_speakers"])].append(row)
        if i % 5 == 0 or i == len(textgrids):
            print(f"[{i}/{len(textgrids)}] sessions; clips so far={len(all_rows)}")

    all_rows = sorted(all_rows, key=lambda r: r["sample_id"])
    write_jsonl(out_root / "manifests" / "test_all.jsonl", all_rows)
    for n in sorted(by_n):
        write_jsonl(
            out_root / "manifests" / f"test_{n}mix.jsonl",
            sorted(by_n[n], key=lambda r: r["sample_id"]),
        )

    summary = {
        "aishell4_test": str(test_root),
        "out_root": str(out_root),
        "merge_gap_s": args.merge_gap_s,
        "min_clip_s": args.min_clip_s,
        "max_clip_s": args.max_clip_s,
        "target_sr": args.target_sr,
        "n_sessions": len(textgrids),
        "n_sessions_with_clips": n_sessions_with_clips,
        "n_clips_total": len(all_rows),
        "n_by_speakers": {str(k): len(v) for k, v in sorted(by_n.items())},
        "mean_duration_s": round(
            float(np.mean([r["duration_s"] for r in all_rows])) if all_rows else 0.0, 4
        ),
        "mean_overlap_ratio": round(
            float(np.mean([r["overlap_ratio"] for r in all_rows])) if all_rows else 0.0, 4
        ),
        "note": (
            "Activity-based clips from original AISHELL-4 test (not high-overlap curated). "
            "Transcripts are exact full TextGrid utterances inside each clip. "
            "No clean per-speaker stems; score CER only."
        ),
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
