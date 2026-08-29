#!/usr/bin/env python3
"""Compare AliMeeting n100 per-sample CER and copy RecorrNet-winning demos."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cer_pct(row: Dict[str, Any]) -> float | None:
    v = row.get("cp_cer")
    return None if v is None else 100.0 * float(v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--sr_per_sample", required=True)
    p.add_argument("--recorr_per_sample", required=True)
    p.add_argument("--sr_est", required=True)
    p.add_argument("--recorr_est", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--n_demos", type=int, default=5)
    args = p.parse_args()

    man = {str(r["sample_id"]): r for r in read_jsonl(Path(args.manifest))}
    sr = {str(r["sample_id"]): r for r in read_jsonl(Path(args.sr_per_sample))}
    re = {str(r["sample_id"]): r for r in read_jsonl(Path(args.recorr_per_sample))}
    ids = sorted(set(man) & set(sr) & set(re))

    joined: List[Dict[str, Any]] = []
    for sid in ids:
        m, a, b = man[sid], sr[sid], re[sid]
        sr_cer, re_cer = cer_pct(a), cer_pct(b)
        if sr_cer is None or re_cer is None:
            continue
        joined.append(
            {
                "sample_id": sid,
                "session_id": m.get("session_id"),
                "num_speakers": m.get("num_speakers"),
                "duration_s": m.get("duration_s"),
                "overlap_ratio": m.get("overlap_ratio"),
                "texts_norm": m.get("texts_norm"),
                "sr_cp_cer_pct": round(sr_cer, 2),
                "recorr_cp_cer_pct": round(re_cer, 2),
                "delta_sr_minus_recorr": round(sr_cer - re_cer, 2),
                "sr_pred_streams": a.get("hyp_chars"),
                "mix_path": m.get("mix_path"),
            }
        )

    wins = [r for r in joined if r["delta_sr_minus_recorr"] > 0]
    by_n: Dict[int, List[float]] = {}
    for r in joined:
        by_n.setdefault(int(r["num_speakers"]), []).append(r["delta_sr_minus_recorr"])

    def mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    # Demos: Recorr actually works (CER not collapsed) and beats SR by a clear margin.
    cand = [
        r
        for r in joined
        if r["delta_sr_minus_recorr"] >= 8.0
        and r["recorr_cp_cer_pct"] <= 45.0
        and int(r["num_speakers"]) >= 2
        and float(r["overlap_ratio"] or 0) >= 0.03
        and float(r["duration_s"] or 0) >= 3.0
    ]
    cand.sort(
        key=lambda r: (
            -r["delta_sr_minus_recorr"],
            r["recorr_cp_cer_pct"],
            -float(r["overlap_ratio"] or 0),
        )
    )
    if len(cand) < args.n_demos:
        extra = [
            r
            for r in joined
            if r["sample_id"] not in {c["sample_id"] for c in cand}
            and r["delta_sr_minus_recorr"] > 0
            and r["recorr_cp_cer_pct"] <= 55.0
        ]
        extra.sort(key=lambda r: (-r["delta_sr_minus_recorr"], r["recorr_cp_cer_pct"]))
        cand.extend(extra)
    demos = cand[: args.n_demos]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(demos, start=1):
        sid = d["sample_id"]
        dest = out_dir / f"{i:02d}_{sid}"
        dest.mkdir(parents=True, exist_ok=True)
        mix = Path(str(d["mix_path"]))
        if mix.exists():
            shutil.copy2(mix, dest / "mix.wav")
        sr_src = Path(args.sr_est) / sid
        re_src = Path(args.recorr_est) / sid
        if sr_src.is_dir():
            for wav in sorted(sr_src.glob("s*.wav")):
                shutil.copy2(wav, dest / f"sr_{wav.name}")
        if re_src.is_dir():
            for wav in sorted(re_src.glob("s*.wav")):
                shutil.copy2(wav, dest / f"recorr_{wav.name}")
        (dest / "meta.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "n_scored": len(joined),
        "sr_mean_cp_cer_pct": round(mean([r["sr_cp_cer_pct"] for r in joined]), 2),
        "recorr_mean_cp_cer_pct": round(mean([r["recorr_cp_cer_pct"] for r in joined]), 2),
        "mean_delta_sr_minus_recorr": round(mean([r["delta_sr_minus_recorr"] for r in joined]), 2),
        "n_recorr_wins": len(wins),
        "n_sr_wins": sum(1 for r in joined if r["delta_sr_minus_recorr"] < 0),
        "n_tie": sum(1 for r in joined if r["delta_sr_minus_recorr"] == 0),
        "delta_by_n_spks": {
            str(n): {
                "n": len(xs),
                "mean_delta": round(mean(xs), 2),
            }
            for n, xs in sorted(by_n.items())
        },
        "demos": demos,
        "demo_dir": str(out_dir),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
