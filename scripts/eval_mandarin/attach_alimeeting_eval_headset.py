#!/usr/bin/env python3
"""Attach TextGrid-gated Eval headset stems to AliMeeting eval_n100 clips.

Far-field mix stays the same. Writes s{k}.wav next to mix.wav and a manifest
with real audio_path so SI-SDR/SI-SDRi can run (far estimate vs near headset).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_aishell4_original_test import (  # noqa: E402
    parse_textgrid,
    resample_audio,
)
from prepare_alimeeting_train_clips import gate_stem, load_ch0  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/alimeeting_eval_8k/manifests/eval_n100.jsonl"),
    )
    parser.add_argument(
        "--out_manifest",
        type=Path,
        default=Path("data/alimeeting_eval_8k/manifests/eval_n100_headset.jsonl"),
    )
    parser.add_argument(
        "--near_dir",
        type=Path,
        default=Path("data/alimeeting/Eval_Ali/Eval_Ali_near/audio_dir"),
    )
    parser.add_argument(
        "--textgrid_dir",
        type=Path,
        default=Path("data/alimeeting/Eval_Ali/Eval_Ali_far/textgrid_dir"),
    )
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    tg_cache = {}
    near_cache = {}
    n_ok = 0
    for row in rows:
        session = row["session_id"]
        start = float(row["clip_start_s"])
        end = float(row["clip_end_s"])
        mix_path = Path(row["mix_path"])
        mix, sr_mix = sf.read(str(mix_path), dtype="float32", always_2d=False)
        if mix.ndim == 2:
            mix = mix.mean(axis=1)
        n_m = len(mix)
        tg_path = args.textgrid_dir / f"{session}.TextGrid"
        if session not in tg_cache:
            tg_cache[session] = parse_textgrid(tg_path)
        intervals = tg_cache[session]
        sources = []
        for i, src in enumerate(row["sources"], start=1):
            spk = src["speaker"]
            near_path = args.near_dir / f"{session}_{spk}.wav"
            if not near_path.exists():
                raise FileNotFoundError(near_path)
            if str(near_path) not in near_cache:
                wav, sr_n = sf.read(str(near_path), dtype="float32", always_2d=True)
                near_cache[str(near_path)] = (np.asarray(wav[:, 0], dtype=np.float32), int(sr_n))
            nwav, sr_n = near_cache[str(near_path)]
            j0 = max(0, int(round(start * sr_n)))
            j1 = min(len(nwav), int(round(end * sr_n)))
            sl = resample_audio(nwav[j0:j1], sr_n, sr_mix)
            if len(sl) < n_m:
                sl = np.pad(sl, (0, n_m - len(sl)))
            else:
                sl = sl[:n_m]
            gated = gate_stem(sl, sr_mix, intervals, spk, start, end)
            stem_path = mix_path.parent / f"s{i}.wav"
            sf.write(str(stem_path), gated, sr_mix)
            item = dict(src)
            item["audio_path"] = str(stem_path.resolve())
            sources.append(item)
        row["sources"] = sources
        n_ok += 1
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {n_ok} rows with headset stems -> {args.out_manifest}")


if __name__ == "__main__":
    main()
