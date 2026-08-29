#!/usr/bin/env python3
"""Prepare ~100 unknown-N 8 kHz clips from AliMeeting Eval far-field audio.

Uses CH0 of the 8-channel array (M2MeT Ali-far) plus TextGrid transcripts.
No clean stems; score CER only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_aishell4_original_test import (  # noqa: E402
    normalize_zh_text,
    pack_clips,
    parse_textgrid,
    resample_audio,
    speaker_texts,
    multi_speaker_overlap_duration,
    write_jsonl,
)


def find_eval_roots(raw_root: Path) -> Tuple[Path, Path]:
    candidates = [
        (raw_root / "Eval_Ali_far", raw_root / "Eval_Ali_far"),
        (raw_root / "Eval_Ali" / "Eval_Ali_far", raw_root / "Eval_Ali" / "Eval_Ali_far"),
        (raw_root / "Eval_Ali_far" / "audio_dir", raw_root / "Eval_Ali_far" / "textgrid_dir"),
    ]
    for audio_hint, tg_hint in candidates:
        audio_dir = audio_hint / "audio_dir" if (audio_hint / "audio_dir").is_dir() else audio_hint
        tg_dir = tg_hint / "textgrid_dir" if (tg_hint / "textgrid_dir").is_dir() else tg_hint
        wavs = list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.WAV"))
        tgs = list(tg_dir.glob("*.TextGrid")) + list(tg_dir.glob("*.textgrid"))
        if wavs and tgs:
            return audio_dir, tg_dir
    raise FileNotFoundError(
        f"Could not find Eval_Ali_far audio_dir/ + textgrid_dir/ under {raw_root}"
    )


def find_audio(session_id: str, wav_dir: Path) -> Path:
    stems = {session_id, session_id.replace("-far", ""), session_id + "-far"}
    for stem in stems:
        for ext in (".wav", ".WAV", ".flac", ".FLAC"):
            p = wav_dir / f"{stem}{ext}"
            if p.exists():
                return p
    matches = []
    for p in wav_dir.iterdir():
        if p.suffix.lower() in {".wav", ".flac"} and session_id in p.stem:
            matches.append(p)
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"No far-field audio for {session_id} under {wav_dir}")


def load_ch0(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mix = audio[:, 0]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1.0:
        mix = mix / peak
    elif peak > 0.95:
        mix = mix * (0.95 / peak)
    return np.asarray(mix, dtype=np.float32), int(sr)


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
    clips = pack_clips(intervals, merge_gap_s=merge_gap_s, min_clip_s=min_clip_s, max_clip_s=max_clip_s)
    if not clips:
        return []
    audio_path = find_audio(session_id, wav_dir)
    mix, sr = load_ch0(audio_path)
    rows: List[Dict] = []
    for clip in clips:
        texts = speaker_texts(clip.intervals)
        texts_norm = {spk: normalize_zh_text(t) for spk, t in texts.items()}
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
            wav8k = resample_audio(mix[i0:i1], sr, target_sr)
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
                "dataset": "alimeeting-eval-8k",
                "sample_id": sample_id,
                "split": "eval",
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


def stratified_sample(rows: List[Dict], n_keep: int, seed: int) -> List[Dict]:
    """Keep ~100 clips: prefer 2–8 s, mix speaker counts, some overlap for N>=2."""
    rng = random.Random(seed)
    usable = [
        r
        for r in rows
        if 2.0 <= float(r["duration_s"]) <= 12.0
        and sum(len(t) for t in r["texts_norm"].values()) >= 8
    ]
    by_n: Dict[int, List[Dict]] = defaultdict(list)
    for r in usable:
        by_n[int(r["num_speakers"])].append(r)

    # Target mix for unknown-N meeting windows (not 4/5-heavy Aishell1mix).
    quotas = {1: 25, 2: 40, 3: 20, 4: 15}
    picked: List[Dict] = []
    leftover: List[Dict] = []
    for n, quota in quotas.items():
        pool = by_n.get(n, [])
        if n >= 2:
            pool = sorted(pool, key=lambda r: (-float(r["overlap_ratio"]), -float(r["duration_s"])))
            # Keep some overlap-heavy, then fill randomly from the rest.
            hot = [r for r in pool if float(r["overlap_ratio"]) >= 0.05]
            cold = [r for r in pool if float(r["overlap_ratio"]) < 0.05]
            rng.shuffle(cold)
            ordered = hot + cold
        else:
            rng.shuffle(pool)
            ordered = pool
        take = ordered[:quota]
        picked.extend(take)
        leftover.extend(ordered[quota:])

    if len(picked) < n_keep:
        rng.shuffle(leftover)
        picked.extend(leftover[: n_keep - len(picked)])
    elif len(picked) > n_keep:
        rng.shuffle(picked)
        picked = picked[:n_keep]
    return sorted(picked, key=lambda r: r["sample_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_root", type=Path, default=Path("data/alimeeting"))
    parser.add_argument("--out_root", type=Path, default=Path("data/alimeeting_eval_8k"))
    parser.add_argument("--n_keep", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--merge_gap_s", type=float, default=0.5)
    parser.add_argument("--min_clip_s", type=float, default=1.0)
    parser.add_argument("--max_clip_s", type=float, default=12.0)
    parser.add_argument("--target_sr", type=int, default=8000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    audio_dir, tg_dir = find_eval_roots(args.raw_root.resolve())
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    textgrids = sorted(list(tg_dir.glob("*.TextGrid")) + list(tg_dir.glob("*.textgrid")))
    if not textgrids:
        raise SystemExit(f"No TextGrids under {tg_dir}")

    all_rows: List[Dict] = []
    by_n: Dict[int, List[Dict]] = defaultdict(list)
    for i, tg in enumerate(textgrids, start=1):
        session_id = tg.stem
        rows = process_session(
            session_id=session_id,
            textgrid=tg,
            wav_dir=audio_dir,
            out_root=out_root,
            merge_gap_s=args.merge_gap_s,
            min_clip_s=args.min_clip_s,
            max_clip_s=args.max_clip_s,
            target_sr=args.target_sr,
            overwrite=args.overwrite,
        )
        all_rows.extend(rows)
        for row in rows:
            by_n[int(row["num_speakers"])].append(row)
        print(f"[{i}/{len(textgrids)}] {session_id}: {len(rows)} clips (total={len(all_rows)})")

    all_rows = sorted(all_rows, key=lambda r: r["sample_id"])
    write_jsonl(out_root / "manifests" / "eval_all.jsonl", all_rows)
    for n in sorted(by_n):
        write_jsonl(out_root / "manifests" / f"eval_{n}mix.jsonl", sorted(by_n[n], key=lambda r: r["sample_id"]))

    sampled = stratified_sample(all_rows, n_keep=args.n_keep, seed=args.seed)
    write_jsonl(out_root / "manifests" / f"eval_n{args.n_keep}.jsonl", sampled)
    sampled_by_n: Dict[int, int] = defaultdict(int)
    for r in sampled:
        sampled_by_n[int(r["num_speakers"])] += 1

    summary = {
        "audio_dir": str(audio_dir),
        "textgrid_dir": str(tg_dir),
        "out_root": str(out_root),
        "n_sessions": len(textgrids),
        "n_clips_total": len(all_rows),
        "n_by_speakers": {str(k): len(v) for k, v in sorted(by_n.items())},
        "n_sampled": len(sampled),
        "sampled_by_speakers": {str(k): v for k, v in sorted(sampled_by_n.items())},
        "sampled_mean_duration_s": round(float(np.mean([r["duration_s"] for r in sampled])) if sampled else 0.0, 4),
        "sampled_mean_overlap_ratio": round(
            float(np.mean([r["overlap_ratio"] for r in sampled])) if sampled else 0.0, 4
        ),
        "mix_channel": "CH0",
        "note": "Unknown-N eval clips. Transcripts from TextGrid. No clean stems.",
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
