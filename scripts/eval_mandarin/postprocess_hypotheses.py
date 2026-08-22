#!/usr/bin/env python3
"""Reference-free guardrails for Mandarin ASR hypotheses.

The postprocessor is intentionally conservative and does not read reference
transcripts.  It can blank hypotheses that speak implausibly fast for the clip
duration, and it can blank near-duplicate hypotheses inside the same mixture.
This is useful when a downstream metric or command router should prefer silence
over ASR hallucinated insertions from badly separated streams.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf


CJK_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002a6df\U0002a700-\U0002b73f"
    r"\U0002b740-\U0002b81f\U0002b820-\U0002ceaf"
    r"\U0002ceb0-\U0002ebef]"
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    chars: List[str] = []
    for ch in str(text).lower():
        if CJK_RE.fullmatch(ch):
            chars.append(ch)
        elif ch.isascii() and ch.isalnum():
            chars.append(ch)
    return "".join(chars)


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def text_similarity(left: str, right: str) -> float:
    a = normalize_text(left)
    b = normalize_text(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - edit_distance(list(a), list(b)) / float(max(len(a), len(b)))


def load_durations(manifest: Path) -> Dict[str, float]:
    durations: Dict[str, float] = {}
    for row in read_jsonl(manifest):
        sample_id = str(row["sample_id"])
        try:
            durations[sample_id] = float(row.get("duration_s") or 0.0)
        except (TypeError, ValueError):
            durations[sample_id] = 0.0
    return durations


def blank_hypothesis(hyp: Dict[str, Any], reason: str) -> None:
    if "asr_guard_original_text" not in hyp:
        hyp["asr_guard_original_text"] = str(hyp.get("text", ""))
    reasons = hyp.get("asr_guard_blank_reason")
    if isinstance(reasons, list):
        if reason not in reasons:
            reasons.append(reason)
    elif reasons:
        hyp["asr_guard_blank_reason"] = [str(reasons), reason]
    else:
        hyp["asr_guard_blank_reason"] = [reason]
    hyp["text"] = ""


def stream_peak(est_dir: Optional[Path], sample_id: str, src_idx: int) -> float:
    if est_dir is None:
        return 0.0
    path = est_dir / sample_id / f"s{src_idx}.wav"
    if not path.exists():
        return 0.0
    data, _ = sf.read(str(path), dtype="float32")
    return float(np.abs(data).max())


def hypothesis_src_idx(hyp: Dict[str, Any], fallback: int) -> int:
    for key in ("src_idx", "source", "stream"):
        if key in hyp:
            try:
                return int(hyp[key])
            except (TypeError, ValueError):
                pass
    return fallback


def apply_leakage_guard(
    hypotheses: List[Dict[str, Any]],
    peaks: Sequence[float],
    *,
    peak_ratio_max: float,
    sim_strong: float,
    sim_weak: float,
) -> int:
    """Blank quiet streams that look like leakage copies of a louder stream."""
    if peak_ratio_max <= 0.0:
        return 0

    texts = [str(hyp.get("text", "")) for hyp in hypotheses]
    norms = [normalize_text(text) for text in texts]
    active = [bool(norm) for norm in norms]
    max_peak = max(peaks) if peaks else 0.0
    if max_peak <= 0.0:
        return 0

    blanked = 0
    for i, hyp in enumerate(hypotheses):
        if not active[i]:
            continue
        rel_peak = peaks[i] / max_peak
        if rel_peak >= peak_ratio_max:
            continue
        for j in range(len(hypotheses)):
            if i == j or not active[j]:
                continue
            if peaks[j] < peaks[i]:
                continue
            sim = text_similarity(texts[i], texts[j])
            ni, nj = len(norms[i]), len(norms[j])
            if sim >= sim_strong or (ni and nj and ni / nj <= 0.6 and sim >= sim_weak):
                blank_hypothesis(hyp, "low_energy_leakage")
                active[i] = False
                blanked += 1
                break
    return blanked


def apply_orphan_garble_guard(
    hypotheses: List[Dict[str, Any]],
    peaks: Sequence[float],
    *,
    peak_ratio_max: float,
    orphan_sim_max: float,
    min_chars: int,
) -> int:
    """Blank quiet streams with unrelated text (likely overcount junk)."""
    if peak_ratio_max <= 0.0:
        return 0

    texts = [str(hyp.get("text", "")) for hyp in hypotheses]
    norms = [normalize_text(text) for text in texts]
    active = [bool(norm) for norm in norms]
    max_peak = max(peaks) if peaks else 0.0
    if max_peak <= 0.0:
        return 0

    blanked = 0
    for i, hyp in enumerate(hypotheses):
        if not active[i] or len(norms[i]) < min_chars:
            continue
        if peaks[i] / max_peak >= peak_ratio_max:
            continue
        best = 0.0
        for j in range(len(hypotheses)):
            if i == j or not active[j]:
                continue
            best = max(best, text_similarity(texts[i], texts[j]))
        if best < orphan_sim_max:
            blank_hypothesis(hyp, "low_energy_orphan")
            active[i] = False
            blanked += 1
    return blanked


def apply_duplicate_guard(hypotheses: List[Dict[str, Any]], threshold: float) -> int:
    if threshold <= 0.0:
        return 0

    texts = [str(hyp.get("text", "")) for hyp in hypotheses]
    norms = [normalize_text(text) for text in texts]
    visited = [False] * len(hypotheses)
    blanked = 0
    for start in range(len(hypotheses)):
        if visited[start] or not norms[start]:
            continue
        stack = [start]
        component: List[int] = []
        visited[start] = True
        while stack:
            idx = stack.pop()
            component.append(idx)
            for other in range(len(hypotheses)):
                if visited[other] or not norms[other]:
                    continue
                if text_similarity(texts[idx], texts[other]) >= threshold:
                    visited[other] = True
                    stack.append(other)
        if len(component) <= 1:
            continue
        keep = min(component, key=lambda idx: (len(norms[idx]), idx))
        for idx in component:
            if idx == keep:
                continue
            blank_hypothesis(hypotheses[idx], "near_duplicate")
            blanked += 1
    return blanked


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply reference-free Mandarin ASR hallucination guards.")
    parser.add_argument("--manifest", required=True, help="Manifest with sample_id and duration_s")
    parser.add_argument("--hyp_jsonl", required=True, help="Input ASR hypotheses JSONL")
    parser.add_argument("--out_hyp_jsonl", required=True)
    parser.add_argument(
        "--max_chars_per_second",
        type=float,
        default=0.0,
        help="Blank hypotheses above this normalized character rate; 0 disables the guard.",
    )
    parser.add_argument(
        "--duplicate_similarity_threshold",
        type=float,
        default=0.0,
        help="Blank near-duplicate hypotheses within one mixture; 0 disables the guard.",
    )
    parser.add_argument(
        "--est_dir",
        default=None,
        help="Separated wav root for optional low-energy leakage guards.",
    )
    parser.add_argument(
        "--leakage_peak_ratio",
        type=float,
        default=0.0,
        help="Relative peak threshold vs loudest stream; 0 disables leakage guards.",
    )
    parser.add_argument("--leakage_sim_strong", type=float, default=0.70)
    parser.add_argument("--leakage_sim_weak", type=float, default=0.55)
    parser.add_argument("--orphan_sim_max", type=float, default=0.55)
    parser.add_argument("--orphan_min_chars", type=int, default=4)
    parser.add_argument("--summary_json", default=None)
    args = parser.parse_args()

    durations = load_durations(Path(args.manifest))
    rows = read_jsonl(Path(args.hyp_jsonl))
    est_dir = Path(args.est_dir) if args.est_dir else None
    summary = {
        "num_examples": len(rows),
        "num_hypotheses": 0,
        "blanked_chars_per_second": 0,
        "blanked_near_duplicate": 0,
        "blanked_low_energy_leakage": 0,
        "blanked_low_energy_orphan": 0,
        "max_chars_per_second": args.max_chars_per_second,
        "duplicate_similarity_threshold": args.duplicate_similarity_threshold,
        "est_dir": str(est_dir) if est_dir else None,
        "leakage_peak_ratio": args.leakage_peak_ratio,
    }

    out_path = Path(args.out_hyp_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            sample_id = str(row["sample_id"])
            duration_s = durations.get(sample_id, 0.0)
            raw_hyps = row.get("hypotheses") or row.get("hyps") or []
            hypotheses = raw_hyps if isinstance(raw_hyps, list) else []
            for hyp in hypotheses:
                if not isinstance(hyp, dict):
                    continue
                summary["num_hypotheses"] += 1
                norm = normalize_text(str(hyp.get("text", "")))
                if (
                    args.max_chars_per_second > 0.0
                    and duration_s > 0.0
                    and len(norm) / duration_s > args.max_chars_per_second
                ):
                    if norm:
                        summary["blanked_chars_per_second"] += 1
                    blank_hypothesis(hyp, "chars_per_second")
            hyps = [hyp for hyp in hypotheses if isinstance(hyp, dict)]
            summary["blanked_near_duplicate"] += apply_duplicate_guard(
                hyps,
                args.duplicate_similarity_threshold,
            )
            if args.leakage_peak_ratio > 0.0 and est_dir is not None:
                peaks = [
                    stream_peak(est_dir, sample_id, hypothesis_src_idx(hyp, idx + 1))
                    for idx, hyp in enumerate(hyps)
                ]
                summary["blanked_low_energy_leakage"] += apply_leakage_guard(
                    hyps,
                    peaks,
                    peak_ratio_max=args.leakage_peak_ratio,
                    sim_strong=args.leakage_sim_strong,
                    sim_weak=args.leakage_sim_weak,
                )
                summary["blanked_low_energy_orphan"] += apply_orphan_garble_guard(
                    hyps,
                    peaks,
                    peak_ratio_max=args.leakage_peak_ratio,
                    orphan_sim_max=args.orphan_sim_max,
                    min_chars=args.orphan_min_chars,
                )
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
