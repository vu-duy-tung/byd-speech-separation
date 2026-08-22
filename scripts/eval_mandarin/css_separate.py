#!/usr/bin/env python3
"""Continuous speech separation (CSS) helpers for SR_CorrNet_SS.

LibriCSS-style sliding window on top of the SS var-spk model:

  history / center / future = 1.2 s / 0.8 s / 0.4 s  (window = 2.4 s)
  hop = center = 0.8 s
  stitch adjacent chunks by maximizing overlap correlation

For the fine-tuned ``1ch_aishell1mix_var_2_3spk`` (var up to 5) checkpoint,
the attractor presence head chooses active speakers per window
(``n_spks=None``).  Output is padded to ``max_n_spks`` stream slots for
stable stitching across windows with different active counts.
"""
from __future__ import annotations

import itertools
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


def _as_mono(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=0) if wav.shape[0] <= 8 and wav.shape[0] < wav.shape[1] else wav.mean(axis=1)
    return wav.reshape(-1)


def _fit_length(wav: np.ndarray, length: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) == length:
        return wav
    if len(wav) > length:
        return wav[:length]
    return np.pad(wav, (0, length - len(wav)))


def _corr_score(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    a = a.astype(np.float64) - float(np.mean(a))
    b = b.astype(np.float64) - float(np.mean(b))
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    return float(np.dot(a, b) / denom)


def _mse_score(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return -float(np.mean((a - b) ** 2))


def best_permutation(
    prev: Sequence[np.ndarray],
    curr: Sequence[np.ndarray],
    overlap: int,
    metric: str = "corr",
) -> List[int]:
    """Permute ``curr`` streams to best match ``prev`` on the overlap region."""
    n = len(prev)
    if n == 0:
        return []
    if overlap <= 0:
        return list(range(n))

    prev_ov = [_fit_length(p, len(p))[-overlap:] for p in prev]
    curr_ov = [_fit_length(c, len(c))[:overlap] for c in curr]
    while len(curr_ov) < n:
        curr_ov.append(np.zeros_like(prev_ov[0]))
    while len(prev_ov) < len(curr_ov):
        prev_ov.append(np.zeros_like(curr_ov[0]))
    n = max(len(prev_ov), len(curr_ov))

    score_fn = _mse_score if metric == "mse" else _corr_score
    best_perm = list(range(n))
    best_score = -1e30
    for perm in itertools.permutations(range(n)):
        score = 0.0
        for i, j in enumerate(perm):
            score += score_fn(prev_ov[i], curr_ov[j])
        if score > best_score:
            best_score = score
            best_perm = list(perm)
    return best_perm


def _istft_streams(model, stft_out: torch.Tensor, mix_std: float, length: int) -> List[np.ndarray]:
    """stft_out: (N, F, T) complex on device -> list of mono float32 length ``length``."""
    estimates: List[np.ndarray] = []
    for i in range(stft_out.shape[0]):
        wav = model.engine.istft(stft_out[i], cplx=True, squeeze=True)
        arr = wav.detach().float().cpu().numpy().reshape(-1) * mix_std
        estimates.append(_fit_length(np.asarray(arr, dtype=np.float32), length))
    return estimates


def separate_window(
    model,
    mix_win: np.ndarray,
    max_n_spks: int,
    silence_rel_energy: float = 1e-3,
    presence_thres: float = 0.5,
) -> List[np.ndarray]:
    """Separate one CSS window into ``max_n_spks`` ordered stream slots.

    Speaker count is inferred by the attractor presence head. Stream order
    follows attractor index (no energy re-ranking).  Inactive / near-silent
    slots are zeroed so stitching keeps a stable K_max layout.
    """
    mix_t = torch.from_numpy(np.asarray(mix_win, dtype=np.float32))
    if mix_t.dim() == 1:
        mix_t = mix_t.unsqueeze(0)
    mix_std = float(mix_t.std().item()) + 1e-8
    mix_norm = mix_t / mix_std
    device = model.device
    mixture_stft = model.engine.stft(mix_norm.to(device), cplx=True)

    chunk = model.engine.infer_chunk(mixture_stft)
    stft_full = chunk["stft_out"]  # (N_raw, M_o, F, T) before / after ref_ch depending on path
    # infer_chunk returns (N, M_o, F, T); extract ref_ch like _single_pass_session.
    if stft_full.dim() == 4:
        stft_out = stft_full[:, model.engine.ref_ch, :, :]
    else:
        stft_out = stft_full

    # Presence head already chose K; optionally tighten with presence probs.
    pres = chunk.get("pres") or {}
    probs = pres.get("probs") if isinstance(pres, dict) else None
    if probs is not None and probs.numel() > 2:
        # probs: (1, max_n_spks+2) — index 0 is a residual/presence token; 1..K speakers.
        p = probs.detach().float().cpu().numpy().reshape(-1)
        spk_probs = p[1 : 1 + max_n_spks]
        active = [i for i, pr in enumerate(spk_probs) if pr >= presence_thres]
        if active:
            # Keep attractor order; take contiguous prefix up to last active, matching
            # the model's own selection rule (first estimated_K attractors).
            k = max(active) + 1
            stft_out = stft_out[:k]

    estimates = _istft_streams(model, stft_out, mix_std=mix_std, length=len(mix_win))
    estimates = estimates[:max_n_spks]
    while len(estimates) < max_n_spks:
        estimates.append(np.zeros(len(mix_win), dtype=np.float32))

    # Energy gate: zero negligible streams (presence head is often over-confident
    # on real meetings even when the waveform is near-silent).
    if silence_rel_energy > 0 and estimates:
        energies = [float(np.mean(np.square(e))) for e in estimates]
        peak = max(energies) if energies else 0.0
        if peak > 0:
            for i, e in enumerate(energies):
                if e < peak * silence_rel_energy:
                    estimates[i] = np.zeros(len(mix_win), dtype=np.float32)
    return estimates


def css_separate(
    model,
    mixture: np.ndarray,
    sample_rate: int = 8000,
    max_n_spks: int = 5,
    hist_s: float = 1.2,
    cur_s: float = 0.8,
    fut_s: float = 0.4,
    stitch_metric: str = "corr",
    silence_rel_energy: float = 1e-3,
    presence_thres: float = 0.5,
    device: Optional[str] = None,
) -> List[np.ndarray]:
    """Run continuous separation with dynamic per-window speaker count.

    Args:
        model: ``SSInference`` (var-spk checkpoint).
        mixture: mono waveform.
        max_n_spks: number of continuous output stream slots (model capacity, 5).
    """
    max_n_spks = int(max_n_spks)
    mix = _as_mono(mixture)
    n_total = len(mix)
    if n_total == 0:
        return [np.zeros(0, dtype=np.float32) for _ in range(max_n_spks)]

    hist = int(round(hist_s * sample_rate))
    cur = int(round(cur_s * sample_rate))
    fut = int(round(fut_s * sample_rate))
    win = hist + cur + fut
    hop = cur
    if hop <= 0 or win <= hop:
        raise ValueError(f"Invalid CSS layout: hist={hist} cur={cur} fut={fut}")

    pad_right = 0
    if n_total < win:
        pad_right = win - n_total
    else:
        last_start = 0
        while last_start + win < n_total + pad_right:
            last_start += hop
        need = last_start + win - n_total
        pad_right = max(0, need)
    if pad_right:
        mix = np.pad(mix, (0, pad_right))

    streams: List[List[np.ndarray]] = [[] for _ in range(max_n_spks)]
    prev_full: Optional[List[np.ndarray]] = None
    starts = list(range(0, len(mix) - win + 1, hop))
    if not starts:
        starts = [0]

    for idx, start in enumerate(starts):
        chunk = mix[start : start + win]
        est = separate_window(
            model,
            chunk,
            max_n_spks=max_n_spks,
            silence_rel_energy=silence_rel_energy,
            presence_thres=presence_thres,
        )
        if device and str(device).startswith("cuda"):
            torch.cuda.synchronize()

        if prev_full is not None:
            overlap = win - hop
            perm = best_permutation(prev_full, est, overlap=overlap, metric=stitch_metric)
            est = [est[j] for j in perm]

        if idx == 0:
            for k in range(max_n_spks):
                streams[k].append(est[k][: hist + cur])
        else:
            for k in range(max_n_spks):
                streams[k].append(est[k][hist : hist + cur])

        if idx == len(starts) - 1:
            for k in range(max_n_spks):
                streams[k].append(est[k][hist + cur :])

        prev_full = est

    out = [np.concatenate(parts).astype(np.float32, copy=False) for parts in streams]
    return [_fit_length(o, n_total) for o in out]
