#!/usr/bin/env python3
"""Cut AliMeeting Train far-CH0 mixtures + TextGrid-gated headset stems at 8 kHz.

Eval stays held out. Session-level train/valid split (no clip leakage).
Writes wavs on NAS and SCP lists under data/scp/scp_aishell1mix_ver2/{N}mix_headset/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_aishell4_original_test import (  # noqa: E402
    Interval,
    normalize_zh_text,
    pack_clips,
    parse_textgrid,
    resample_audio,
)


def find_far_wav(session_id: str, wav_dir: Path) -> Path:
    matches = [
        p
        for p in wav_dir.iterdir()
        if p.suffix.lower() in {".wav", ".flac"}
        and (p.stem == session_id or p.stem.startswith(session_id + "_"))
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"far wav for {session_id}: {matches}")
    return matches[0]


def load_ch0(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mix = audio[:, 0]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1.0:
        mix = mix / peak
    elif peak > 0.95:
        mix = mix * (0.95 / peak)
    return np.asarray(mix, dtype=np.float32), int(sr)


def gate_stem(
    wav: np.ndarray,
    sr: int,
    intervals: List[Interval],
    speaker: str,
    clip_start: float,
    clip_end: float,
) -> np.ndarray:
    out = np.zeros_like(wav)
    for iv in intervals:
        if iv.speaker != speaker:
            continue
        lo = max(iv.start, clip_start)
        hi = min(iv.end, clip_end)
        if hi <= lo:
            continue
        i0 = max(0, int(round((lo - clip_start) * sr)))
        i1 = min(len(wav), int(round((hi - clip_start) * sr)))
        if i1 > i0:
            out[i0:i1] = wav[i0:i1]
    return out


def process_session(args: Tuple) -> List[Dict]:
    (
        session_id,
        split,
        far_tg,
        far_wav_dir,
        near_wav_dir,
        out_root,
        merge_gap_s,
        min_clip_s,
        max_clip_s,
        target_sr,
        max_n_spks,
        overwrite,
    ) = args
    far_tg = Path(far_tg)
    far_wav_dir = Path(far_wav_dir)
    near_wav_dir = Path(near_wav_dir)
    out_root = Path(out_root)

    intervals = [
        iv for iv in parse_textgrid(far_tg) if normalize_zh_text(iv.text)
    ]
    if not intervals:
        return []
    clips = pack_clips(
        intervals, merge_gap_s=merge_gap_s, min_clip_s=min_clip_s, max_clip_s=max_clip_s
    )
    far_path = find_far_wav(session_id, far_wav_dir)
    mix16, sr_far = load_ch0(far_path)
    near_cache: Dict[str, Tuple[np.ndarray, int]] = {}
    rows: List[Dict] = []

    for clip in clips:
        speakers = sorted(
            {iv.speaker for iv in clip.intervals if normalize_zh_text(iv.text)}
        )
        if not speakers or len(speakers) > max_n_spks:
            continue
        start, end = clip.start, clip.end
        dur = end - start
        if dur < min_clip_s:
            continue
        start_ms = int(round(start * 1000))
        end_ms = int(round(end * 1000))
        sample_id = f"{session_id}_{start_ms:08d}_{end_ms:08d}"
        n = len(speakers)
        clip_dir = out_root / f"{n}mix_headset" / split / sample_id
        mix_out = clip_dir / "mix.wav"
        src_outs = [clip_dir / f"s{i}.wav" for i in range(1, n + 1)]

        missing = False
        for spk in speakers:
            p = near_wav_dir / f"{spk}.wav"
            if not p.exists():
                missing = True
                break
        if missing:
            continue

        need_write = overwrite or (not mix_out.exists()) or any(not p.exists() for p in src_outs)
        if need_write:
            i0 = max(0, int(round(start * sr_far)))
            i1 = min(len(mix16), int(round(end * sr_far)))
            if i1 <= i0:
                continue
            mix = resample_audio(mix16[i0:i1], sr_far, target_sr)
            stems = []
            skip = False
            for spk in speakers:
                if spk not in near_cache:
                    wav, sr_n = sf.read(str(near_wav_dir / f"{spk}.wav"), dtype="float32", always_2d=True)
                    near_cache[spk] = (np.asarray(wav[:, 0], dtype=np.float32), int(sr_n))
                nwav, sr_n = near_cache[spk]
                j0 = max(0, int(round(start * sr_n)))
                j1 = min(len(nwav), int(round(end * sr_n)))
                if j1 <= j0:
                    skip = True
                    break
                sl = resample_audio(nwav[j0:j1], sr_n, target_sr)
                # Align length to mix (near/far files can differ by ~1 s).
                n_m = len(mix)
                if len(sl) < n_m:
                    sl = np.pad(sl, (0, n_m - len(sl)))
                else:
                    sl = sl[:n_m]
                gated = gate_stem(sl, target_sr, clip.intervals, spk, start, end)
                if float(np.max(np.abs(gated))) < 1e-6:
                    skip = True
                    break
                stems.append(gated)
            if skip or len(stems) != n:
                continue
            clip_dir.mkdir(parents=True, exist_ok=True)
            peak = float(np.max(np.abs(mix))) if mix.size else 0.0
            if peak > 0.95:
                mix = mix * (0.95 / peak)
            sf.write(str(mix_out), mix, target_sr)
            for p, stem in zip(src_outs, stems):
                sf.write(str(p), stem, target_sr)
        elif any(not p.exists() for p in [mix_out, *src_outs]):
            continue

        rows.append(
            {
                "sample_id": sample_id,
                "session_id": session_id,
                "split": split,
                "n_spks": n,
                "duration_s": round(dur, 4),
                "mix": str(mix_out.resolve()),
                "srcs": [str(p.resolve()) for p in src_outs],
            }
        )
    return rows


def write_scps(rows: List[Dict], scp_root: Path, split: str) -> Dict[int, int]:
    tag = {"train": "tr", "valid": "cv", "test": "tt"}[split]
    by_n: Dict[int, List[Dict]] = defaultdict(list)
    for r in rows:
        by_n[int(r["n_spks"])].append(r)
    counts = {}
    for n, items in sorted(by_n.items()):
        items = sorted(items, key=lambda x: x["sample_id"])
        d = scp_root / f"{n}mix_headset"
        d.mkdir(parents=True, exist_ok=True)
        mix_p = d / f"{tag}_mix.scp"
        src_ps = [d / f"{tag}_s{i}.scp" for i in range(1, n + 1)]
        fmix = mix_p.open("w")
        fsrcs = [p.open("w") for p in src_ps]
        for r in items:
            key = r["sample_id"]
            fmix.write(f"{key} {r['mix']}\n")
            for fh, src in zip(fsrcs, r["srcs"]):
                fh.write(f"{key} {src}\n")
        fmix.close()
        for fh in fsrcs:
            fh.close()
        counts[n] = len(items)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw_root",
        type=Path,
        default=Path("/mnt/nas/sdc1/alimeeting_slr119"),
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=Path("/mnt/nas/sdc1/alimeeting_slr119/train_clips_8k"),
    )
    parser.add_argument(
        "--scp_root",
        type=Path,
        default=Path("data/scp/scp_aishell1mix_ver2"),
    )
    parser.add_argument("--merge_gap_s", type=float, default=0.5)
    parser.add_argument("--min_clip_s", type=float, default=2.0)
    parser.add_argument("--max_clip_s", type=float, default=8.0)
    parser.add_argument("--target_sr", type=int, default=8000)
    parser.add_argument("--max_n_spks", type=int, default=5)
    parser.add_argument("--valid_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    far_wav = args.raw_root / "Train_Ali_far" / "audio_dir"
    far_tg = args.raw_root / "Train_Ali_far" / "textgrid_dir"
    near_wav = args.raw_root / "Train_Ali_near" / "audio_dir"
    tgs = sorted(far_tg.glob("*.TextGrid"))
    if not tgs:
        raise SystemExit(f"No Train far TextGrids under {far_tg}")

    sessions = [p.stem for p in tgs]
    rng = random.Random(args.seed)
    sess_shuf = list(sessions)
    rng.shuffle(sess_shuf)
    n_valid = max(1, int(round(args.valid_frac * len(sess_shuf))))
    valid_set = set(sess_shuf[:n_valid])
    split_of = {s: ("valid" if s in valid_set else "train") for s in sessions}

    jobs = []
    for tg in tgs:
        sid = tg.stem
        jobs.append(
            (
                sid,
                split_of[sid],
                str(tg),
                str(far_wav),
                str(near_wav),
                str(args.out_root.resolve()),
                args.merge_gap_s,
                args.min_clip_s,
                args.max_clip_s,
                args.target_sr,
                args.max_n_spks,
                args.overwrite,
            )
        )

    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(process_session, job) for job in jobs]
        for i, fut in enumerate(as_completed(futs), start=1):
            part = fut.result()
            rows.extend(part)
            print(f"[{i}/{len(jobs)}] clips_so_far={len(rows)} last_batch={len(part)}", flush=True)

    train_rows = [r for r in rows if r["split"] == "train"]
    valid_rows = [r for r in rows if r["split"] == "valid"]
    scp_root = args.scp_root.resolve()
    tr_c = write_scps(train_rows, scp_root, "train")
    cv_c = write_scps(valid_rows, scp_root, "valid")
    # Dummy test lists so yaml test: keys exist if a subset is ever loaded.
    write_scps(valid_rows[: min(32, len(valid_rows))], scp_root, "test")

    summary = {
        "n_sessions": len(sessions),
        "n_valid_sessions": len(valid_set),
        "n_train_clips": len(train_rows),
        "n_valid_clips": len(valid_rows),
        "train_by_n": tr_c,
        "valid_by_n": cv_c,
        "out_root": str(args.out_root.resolve()),
        "scp_root": str(scp_root),
    }
    n_w = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 2.5}
    synth_w = 40000 * 2 * sum(n_w.values())
    ali_raw = sum(tr_c.get(n, 0) * n_w[n] for n in n_w)
    kind_w = (0.25 * synth_w / ali_raw) if ali_raw > 0 else 0.0
    summary["kind_sample_weight_headset_for_20pct"] = round(kind_w, 4)
    summary["expected_ali_share_if_kind_w"] = 0.20
    out_json = args.out_root / "summary.json"
    args.out_root.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
