#!/usr/bin/env python3
"""Score Mandarin multi-speaker separation + ASR manifests.

The scorer is intentionally dataset-light.  It accepts a JSONL manifest with
mixture audio, reference source audio, and reference transcripts, then evaluates
estimated separated wavs plus hypothesis transcripts with:

* cpCER: concatenated minimum-permutation character error rate
* capped cpCER: same assignment style, but each non-empty reference stream
  contributes at most 100% error.  This keeps ASR hallucinations on very short
  utterances visible without letting a single long insertion dominate the
  aggregate.
* fifo_cer: order-preserving character error rate
* PIT SI-SDR / SI-SDRi
* first-token latency and RTF summaries from latency JSONL logs
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import re
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from tqdm import tqdm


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


def read_jsonl_many(paths: Iterable[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for pattern in paths:
        resolved = [Path(p) for p in glob.glob(pattern)] if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
        for path in resolved:
            if path.exists():
                rows.extend(read_jsonl(path))
    return rows


def normalize_zh_text(text: str, keep_ascii: bool = True) -> str:
    """Normalize Mandarin transcript text for CER.

    Keep CJK codepoints as characters.  ASCII alphanumerics are retained as
    lower-case characters because AliMeeting/AISHELL transcripts may contain
    names, numbers, or English acronyms.  Punctuation, spaces, and markup are
    dropped.
    """
    text = str(text).lower()
    chars: List[str] = []
    for ch in text:
        if CJK_RE.fullmatch(ch):
            chars.append(ch)
        elif keep_ascii and ch.isascii() and ch.isalnum():
            chars.append(ch)
    return "".join(chars)


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n = len(ref)
    m = len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def cer_edits(ref_text: str, hyp_text: str) -> Tuple[int, int]:
    ref = list(normalize_zh_text(ref_text))
    hyp = list(normalize_zh_text(hyp_text))
    return edit_distance(ref, hyp), len(ref)


def cpcer_alignment(
    ref_texts: Sequence[str],
    hyp_texts: Sequence[str],
    max_permutation_speakers: int,
) -> Dict[str, Any]:
    """Return standard and capped cpCER costs for the best speaker assignment."""
    n = max(len(ref_texts), len(hyp_texts))
    if n == 0:
        return {
            "edits": 0,
            "capped_ref_edits": 0,
            "ref_chars": 0,
            "hyp_chars": 0,
            "best_perm": [],
            "best_perm_capped_ref": [],
        }
    if n > max_permutation_speakers:
        raise ValueError(
            f"cpCER permutation over {n} speakers is too expensive; "
            f"increase --max_permutation_speakers if intended."
        )

    refs = list(ref_texts) + [""] * (n - len(ref_texts))
    hyps = list(hyp_texts) + [""] * (n - len(hyp_texts))
    ref_norms = [normalize_zh_text(text) for text in refs]
    hyp_norms = [normalize_zh_text(text) for text in hyps]
    ref_chars = sum(len(text) for text in ref_norms)
    hyp_chars = sum(len(text) for text in hyp_norms)

    edit_matrix: List[List[int]] = []
    capped_matrix: List[List[int]] = []
    for ref_norm in ref_norms:
        edit_row: List[int] = []
        capped_row: List[int] = []
        ref_len = len(ref_norm)
        for hyp_norm in hyp_norms:
            edits = edit_distance(list(ref_norm), list(hyp_norm))
            edit_row.append(edits)
            if ref_len:
                capped_row.append(min(edits, ref_len))
            else:
                capped_row.append(len(hyp_norm))
        edit_matrix.append(edit_row)
        capped_matrix.append(capped_row)

    best_edits: Optional[int] = None
    best_capped_edits: Optional[int] = None
    best_perm: List[int] = []
    best_perm_capped_ref: List[int] = []
    for perm in itertools.permutations(range(n)):
        edits = sum(edit_matrix[ref_idx][hyp_idx] for ref_idx, hyp_idx in enumerate(perm))
        capped_edits = sum(capped_matrix[ref_idx][hyp_idx] for ref_idx, hyp_idx in enumerate(perm))
        if best_edits is None or edits < best_edits:
            best_edits = edits
            best_perm = list(perm)
        if best_capped_edits is None or capped_edits < best_capped_edits:
            best_capped_edits = capped_edits
            best_perm_capped_ref = list(perm)

    return {
        "edits": int(best_edits or 0),
        "capped_ref_edits": int(best_capped_edits or 0),
        "ref_chars": ref_chars,
        "hyp_chars": hyp_chars,
        "best_perm": best_perm,
        "best_perm_capped_ref": best_perm_capped_ref,
    }


def extract_sources(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_sources = row.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"{row.get('sample_id')}: manifest row must include non-empty 'sources'")
    texts = row.get("texts") if isinstance(row.get("texts"), list) else []
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_sources):
        if isinstance(item, dict):
            audio_path = item.get("audio_path") or item.get("source_path") or item.get("path") or item.get("wav")
            text = item.get("text", texts[idx] if idx < len(texts) else "")
            speaker = item.get("speaker") or item.get("speaker_id") or f"spk_{idx}"
        else:
            audio_path = str(item)
            text = texts[idx] if idx < len(texts) else ""
            speaker = f"spk_{idx}"
        if not audio_path:
            raise ValueError(f"{row.get('sample_id')}: source {idx} missing audio path")
        out.append({"audio_path": str(audio_path), "text": str(text), "speaker": str(speaker)})
    return out


def hypothesis_texts(row: Dict[str, Any]) -> List[str]:
    raw = row.get("hypotheses")
    if raw is None:
        raw = row.get("hyps")
    if raw is None:
        raw = row.get("texts")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{row.get('sample_id')}: hypotheses/texts must be a list")
    out: List[str] = []
    for item in raw:
        if isinstance(item, dict):
            out.append(str(item.get("text", "")))
        else:
            out.append(str(item))
    return out


def cpcer_counts(ref_texts: Sequence[str], hyp_texts: Sequence[str], max_permutation_speakers: int) -> Tuple[int, int, List[int]]:
    alignment = cpcer_alignment(ref_texts, hyp_texts, max_permutation_speakers)
    return int(alignment["edits"]), int(alignment["ref_chars"]), list(alignment["best_perm"])


def fifo_cer_counts(ref_texts: Sequence[str], hyp_texts: Sequence[str]) -> Tuple[int, int]:
    n = max(len(ref_texts), len(hyp_texts))
    refs = list(ref_texts) + [""] * (n - len(ref_texts))
    hyps = list(hyp_texts) + [""] * (n - len(hyp_texts))
    edits = 0
    ref_chars = 0
    for ref, hyp in zip(refs, hyps):
        e, c = cer_edits(ref, hyp)
        edits += e
        ref_chars += c
    return edits, ref_chars


def speaker_agnostic_cer_counts(ref_texts: Sequence[str], hyp_texts: Sequence[str]) -> Tuple[int, int]:
    """Concatenate all speakers/streams then compute CER (CSS-style SA proxy).

    Order-sensitive, but useful when #CSS channels << #session speakers so
    cpCER is dominated by unmatched-reference deletions.
    """
    ref = "".join(normalize_zh_text(t) for t in ref_texts)
    hyp = "".join(normalize_zh_text(t) for t in hyp_texts)
    return edit_distance(list(ref), list(hyp)), len(ref)


def load_wav(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float64), int(sr)


def match_length(arrays: Sequence[np.ndarray], mode: str) -> List[np.ndarray]:
    if not arrays:
        return []
    if mode == "min":
        n = min(len(arr) for arr in arrays)
        return [arr[:n] for arr in arrays]
    if mode == "pad":
        n = max(len(arr) for arr in arrays)
        out = []
        for arr in arrays:
            if len(arr) < n:
                arr = np.pad(arr, (0, n - len(arr)))
            out.append(arr)
        return out
    raise ValueError(f"Unknown length mode: {mode}")


def si_sdr(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    estimate = estimate.astype(np.float64)
    target = target.astype(np.float64)
    estimate = estimate - np.mean(estimate)
    target = target - np.mean(target)
    target_energy = np.sum(target**2) + eps
    projection = np.sum(estimate * target) * target / target_energy
    noise = estimate - projection
    return float(10.0 * np.log10((np.sum(projection**2) + eps) / (np.sum(noise**2) + eps)))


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


def score_sisdr(
    row: Dict[str, Any],
    sources: List[Dict[str, Any]],
    est_dir: Path,
    est_pattern: Optional[str],
    length_mode: str,
) -> Dict[str, Any]:
    sample_id = str(row["sample_id"])
    mix, mix_sr = load_wav(Path(str(row["mix_path"])))
    refs = [load_wav(Path(src["audio_path"])) for src in sources]
    est_paths = [resolve_estimate(est_dir, sample_id, idx, est_pattern) for idx in range(1, len(sources) + 1)]
    ests = [load_wav(path) for path in est_paths]
    sample_rates = [mix_sr] + [sr for _, sr in refs] + [sr for _, sr in ests]
    if len(set(sample_rates)) != 1:
        raise ValueError(f"{sample_id}: sample-rate mismatch: {sample_rates}")
    arrays = match_length([mix] + [wav for wav, _ in refs] + [wav for wav, _ in ests], mode=length_mode)
    mix = arrays[0]
    ref_arrays = arrays[1 : 1 + len(sources)]
    est_arrays = arrays[1 + len(sources) :]

    mix_scores = [si_sdr(mix, ref) for ref in ref_arrays]
    mix_avg = float(np.mean(mix_scores))
    best_score = -float("inf")
    best_perm: Optional[Tuple[int, ...]] = None
    best_pair_scores: Optional[List[float]] = None
    for perm in itertools.permutations(range(len(sources))):
        pair_scores = [si_sdr(est_arrays[i], ref_arrays[perm[i]]) for i in range(len(sources))]
        score = float(np.mean(pair_scores))
        if score > best_score:
            best_score = score
            best_perm = perm
            best_pair_scores = pair_scores
    media_s = len(mix) / float(mix_sr) if mix_sr else None
    return {
        "si_sdr_db": best_score,
        "mix_si_sdr_db": mix_avg,
        "si_sdri_db": best_score - mix_avg,
        "best_perm_est_to_ref": list(best_perm) if best_perm is not None else None,
        "pair_si_sdr_db": best_pair_scores,
        "mix_pair_si_sdr_db": mix_scores,
        "estimate_paths": [str(path) for path in est_paths],
        "media_s": media_s,
    }


def _latency_stage(row: Dict[str, Any]) -> str:
    """Map latency proxy strings to comparable pipeline stages."""
    proxy = str(row.get("first_token_latency_proxy", "")).lower()
    if "no_asr" in proxy or "estimated_source" in proxy or proxy.startswith("sep"):
        return "separation"
    if "qwen" in proxy or "asr" in proxy:
        return "asr"
    return "other"


def summarize_latency(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    first = [
        float(row["first_token_latency_s"])
        for row in rows
        if isinstance(row.get("first_token_latency_s"), (int, float))
    ]
    rtfs = [float(row["rtf"]) for row in rows if isinstance(row.get("rtf"), (int, float))]
    walls = [float(row["wall_s"]) for row in rows if isinstance(row.get("wall_s"), (int, float))]
    by_stage: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_stage.setdefault(_latency_stage(row), []).append(row)

    def _stage_summary(stage_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        stage_first = [
            float(row["first_token_latency_s"])
            for row in stage_rows
            if isinstance(row.get("first_token_latency_s"), (int, float))
        ]
        stage_rtfs = [float(row["rtf"]) for row in stage_rows if isinstance(row.get("rtf"), (int, float))]
        stage_walls = [float(row["wall_s"]) for row in stage_rows if isinstance(row.get("wall_s"), (int, float))]
        return {
            "num_latency_records": len(stage_rows),
            "median_first_token_latency_s": median(stage_first) if stage_first else None,
            "mean_first_token_latency_s": mean(stage_first) if stage_first else None,
            "median_rtf": median(stage_rtfs) if stage_rtfs else None,
            "median_wall_s": median(stage_walls) if stage_walls else None,
            "first_token_latency_proxy_values": sorted(
                {str(row.get("first_token_latency_proxy", "")) for row in stage_rows}
            ),
        }

    return {
        "num_latency_records": len(rows),
        "median_first_token_latency_s": median(first) if first else None,
        "mean_first_token_latency_s": mean(first) if first else None,
        "median_rtf": median(rtfs) if rtfs else None,
        "median_wall_s": median(walls) if walls else None,
        "first_token_latency_proxy_values": sorted({str(row.get("first_token_latency_proxy", "")) for row in rows}),
        # Prefer these when comparing systems: do not mix sep + ASR into one median.
        "by_stage": {stage: _stage_summary(stage_rows) for stage, stage_rows in sorted(by_stage.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Mandarin multi-speaker CER, SI-SDRi, and first-token latency.")
    parser.add_argument("--manifest", required=True, help="JSONL with sample_id, mix_path, sources[{audio_path,text,speaker}]")
    parser.add_argument("--hyp_jsonl", default=None, help="JSONL with sample_id and hypotheses/texts list")
    parser.add_argument("--est_dir", default=None, help="Directory containing estimated separated wavs")
    parser.add_argument("--est_pattern", default=None, help="Optional estimate pattern, e.g. '{sample_id}/s{src}.wav'")
    parser.add_argument("--latency_jsonl", nargs="*", default=None)
    parser.add_argument("--length_mode", choices=["min", "pad"], default="min")
    parser.add_argument("--max_permutation_speakers", type=int, default=8)
    parser.add_argument("--skip_missing_estimates", action="store_true")
    parser.add_argument("--metrics_json", default=None)
    parser.add_argument("--per_sample_jsonl", default=None)
    args = parser.parse_args()

    manifest = read_jsonl(Path(args.manifest))
    hyp_by_sample: Dict[str, Dict[str, Any]] = {}
    if args.hyp_jsonl:
        for row in read_jsonl(Path(args.hyp_jsonl)):
            hyp_by_sample[str(row["sample_id"])] = row

    total_cp_edits = total_cp_capped_ref_edits = total_cp_chars = total_hyp_chars = 0
    total_fifo_edits = total_fifo_chars = 0
    total_sa_edits = total_sa_chars = 0
    per_sample: List[Dict[str, Any]] = []
    sisdr_rows: List[Dict[str, Any]] = []
    est_dir = Path(args.est_dir) if args.est_dir else None

    for row in tqdm(manifest, desc="Scoring Mandarin multi-speaker"):
        sample_id = str(row["sample_id"])
        sources = extract_sources(row)
        ref_texts = [src["text"] for src in sources]
        hyp_texts = hypothesis_texts(hyp_by_sample.get(sample_id, {"sample_id": sample_id, "hypotheses": []}))
        cp_alignment = cpcer_alignment(ref_texts, hyp_texts, args.max_permutation_speakers)
        cp_edits = int(cp_alignment["edits"])
        cp_capped_ref_edits = int(cp_alignment["capped_ref_edits"])
        cp_chars = int(cp_alignment["ref_chars"])
        hyp_chars = int(cp_alignment["hyp_chars"])
        cp_perm = list(cp_alignment["best_perm"])
        cp_perm_capped_ref = list(cp_alignment["best_perm_capped_ref"])
        fifo_edits, fifo_chars = fifo_cer_counts(ref_texts, hyp_texts)
        sa_edits, sa_chars = speaker_agnostic_cer_counts(ref_texts, hyp_texts)
        record: Dict[str, Any] = {
            "sample_id": sample_id,
            "num_speakers": len(sources),
            "cp_edits": cp_edits,
            "cp_capped_ref_edits": cp_capped_ref_edits,
            "cp_ref_chars": cp_chars,
            "hyp_chars": hyp_chars,
            "hyp_ref_char_ratio": hyp_chars / cp_chars if cp_chars else None,
            "cp_cer": cp_edits / cp_chars if cp_chars else None,
            "cp_cer_capped_ref": cp_capped_ref_edits / cp_chars if cp_chars else None,
            "cp_best_hyp_perm": cp_perm,
            "cp_best_hyp_perm_capped_ref": cp_perm_capped_ref,
            "fifo_edits": fifo_edits,
            "fifo_ref_chars": fifo_chars,
            "fifo_cer": fifo_edits / fifo_chars if fifo_chars else None,
            "sa_edits": sa_edits,
            "sa_ref_chars": sa_chars,
            "sa_cer": sa_edits / sa_chars if sa_chars else None,
        }
        total_cp_edits += cp_edits
        total_cp_capped_ref_edits += cp_capped_ref_edits
        total_cp_chars += cp_chars
        total_hyp_chars += hyp_chars
        total_fifo_edits += fifo_edits
        total_fifo_chars += fifo_chars
        total_sa_edits += sa_edits
        total_sa_chars += sa_chars

        if est_dir is not None:
            try:
                sisdr = score_sisdr(row, sources, est_dir, args.est_pattern, args.length_mode)
                record.update(sisdr)
                sisdr_rows.append(sisdr)
            except FileNotFoundError:
                if not args.skip_missing_estimates:
                    raise
                record["sisdr_missing"] = True
        per_sample.append(record)

    latency_rows = read_jsonl_many(args.latency_jsonl or [])
    si_sdri_values = [float(row["si_sdri_db"]) for row in sisdr_rows]
    si_sdr_values = [float(row["si_sdr_db"]) for row in sisdr_rows]
    mix_si_sdr_values = [float(row["mix_si_sdr_db"]) for row in sisdr_rows]
    summary: Dict[str, Any] = {
        "dataset": "chinese-multispeaker",
        "num_examples": len(per_sample),
        "primary_cer_variant": "cp_cer",
        "diagnostic_cer_variants": ["cp_cer_capped_ref", "sa_cer"],
        "cp_cer": total_cp_edits / total_cp_chars if total_cp_chars else None,
        "cp_cer_percent": 100.0 * total_cp_edits / total_cp_chars if total_cp_chars else None,
        "cp_edits": total_cp_edits,
        "cp_cer_capped_ref": total_cp_capped_ref_edits / total_cp_chars if total_cp_chars else None,
        "cp_cer_capped_ref_percent": 100.0 * total_cp_capped_ref_edits / total_cp_chars if total_cp_chars else None,
        "cp_capped_ref_edits": total_cp_capped_ref_edits,
        "cp_ref_chars": total_cp_chars,
        "hyp_chars": total_hyp_chars,
        "hyp_ref_char_ratio": total_hyp_chars / total_cp_chars if total_cp_chars else None,
        "fifo_cer": total_fifo_edits / total_fifo_chars if total_fifo_chars else None,
        "fifo_cer_percent": 100.0 * total_fifo_edits / total_fifo_chars if total_fifo_chars else None,
        "fifo_edits": total_fifo_edits,
        "fifo_ref_chars": total_fifo_chars,
        "sa_cer": total_sa_edits / total_sa_chars if total_sa_chars else None,
        "sa_cer_percent": 100.0 * total_sa_edits / total_sa_chars if total_sa_chars else None,
        "sa_edits": total_sa_edits,
        "sa_ref_chars": total_sa_chars,
        "num_sisdr_examples": len(sisdr_rows),
        "mean_si_sdri_db": mean(si_sdri_values) if si_sdri_values else None,
        "mean_si_sdr_db": mean(si_sdr_values) if si_sdr_values else None,
        "mean_mix_si_sdr_db": mean(mix_si_sdr_values) if mix_si_sdr_values else None,
        "latency": summarize_latency(latency_rows),
        "per_sample": per_sample[:20],
        "per_sample_truncated": len(per_sample) > 20,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.metrics_json:
        path = Path(args.metrics_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**summary, "per_sample": per_sample}, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.per_sample_jsonl:
        path = Path(args.per_sample_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in per_sample:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
