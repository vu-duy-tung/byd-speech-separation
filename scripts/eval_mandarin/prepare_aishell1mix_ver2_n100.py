#!/usr/bin/env python3
"""Build a 100-clip 8 kHz ver2 Aishell1Mix test manifest (20 per N, clean+both).

Diverse-condition ver2 test: 10 mix_clean + 10 mix_both per speaker count 1–5.
Writes resampled wavs + a scorer-compatible JSONL.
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
DEFAULT_TX = Path("/data/mino/AISHELL-1/data_aishell/transcript/aishell_transcript_v0.8.txt")
DEFAULT_SCP = Path("data/scp/scp_aishell1mix_ver2")
DEFAULT_OUT = Path("data-bin-mandarin/aishell1mix_ver2_n100")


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


def parse_scp(path: Path) -> List[Tuple[str, Path]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        key, wav = line.split(maxsplit=1)
        rows.append((key, Path(wav)))
    return rows


def utt_ids_from_key(key: str) -> List[str]:
    parts = key.split("__") if "__" in key else [key]
    out = []
    for p in parts:
        u = p[3:] if p.startswith("AS-") else p
        out.append(u)
    return out


def resample_to_8k(src: Path, dst: Path) -> Tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        info = sf.info(str(dst))
        return int(info.frames), 8000
    wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if int(sr) != 8000:
        wav = librosa.resample(wav, orig_sr=int(sr), target_sr=8000)
    sf.write(str(dst), wav, 8000)
    return len(wav), 8000


def build_row(
    key: str,
    mix_src: Path,
    n_spk: int,
    kind: str,
    out_wav: Path,
    transcripts: Dict[str, str],
) -> Dict:
    mix_dst = out_wav / kind / "mix" / f"{key}.wav"
    n_samples, _ = resample_to_8k(mix_src, mix_dst)
    src_root = mix_src.parent.parent
    utt_ids = utt_ids_from_key(key)
    sources = []
    for i in range(1, n_spk + 1):
        src = src_root / f"s{i}" / f"{key}.wav"
        dst = out_wav / kind / f"s{i}" / f"{key}.wav"
        resample_to_8k(src, dst)
        utt_id = utt_ids[i - 1] if i - 1 < len(utt_ids) else utt_ids[0]
        text = transcripts.get(utt_id)
        if text is None:
            raise KeyError(f"Missing transcript for {utt_id} (mixture {key})")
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
        "dataset": "aishell1mix-ver2-n100",
        "sample_id": f"{n_spk}mix_{kind}_{key}",
        "mixture_id": key,
        "split": "test",
        "kind": kind,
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
    parser.add_argument("--scp_dir", type=Path, default=DEFAULT_SCP)
    parser.add_argument("--transcripts", type=Path, default=DEFAULT_TX)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per_n", type=int, default=20, help="Clips per speaker count (half clean, half both)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    transcripts = load_transcripts(args.transcripts)
    half = max(1, args.per_n // 2)
    jobs = []
    for n in range(1, 6):
        for kind, keep in (("clean", half), ("both", args.per_n - half)):
            scp = args.scp_dir / f"{n}mix_{kind}" / "tt_mix.scp"
            items = parse_scp(scp)
            kept = []
            skipped = 0
            for key, mix_src in items:
                utt_ids = utt_ids_from_key(key)
                if len(utt_ids) != n or any(u not in transcripts for u in utt_ids):
                    skipped += 1
                    continue
                kept.append((key, mix_src))
                if len(kept) >= keep:
                    break
            if len(kept) < keep:
                raise RuntimeError(f"{scp}: only {len(kept)} transcript-complete clips (skipped {skipped}), need {keep}")
            print(f"  {n}mix_{kind}: kept {len(kept)} skipped_no_tx={skipped}")
            for key, mix_src in kept:
                jobs.append((key, mix_src, n, kind))

    wav_root = args.out_root / "wav8k"
    man_dir = args.out_root / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(jobs)} ver2 clips -> {args.out_root}")
    rows: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(build_row, key, mix_src, n, kind, wav_root, transcripts)
            for key, mix_src, n, kind in jobs
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="resample"):
            rows.append(fut.result())
    rows.sort(key=lambda r: (r["num_speakers"], r["kind"], r["sample_id"]))
    out_man = man_dir / "test_n100.jsonl"
    with out_man.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"Wrote {len(rows)} -> {out_man}")
    print("by N", dict(Counter(r["num_speakers"] for r in rows)))
    print("by kind", dict(Counter(r["kind"] for r in rows)))


if __name__ == "__main__":
    main()
