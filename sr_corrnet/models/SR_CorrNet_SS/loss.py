import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from math import ceil
from itertools import permutations
from dataclasses import dataclass, field, fields
from loguru import logger
from sr_corrnet.utils.decorators import logger_wraps
from sr_corrnet.utils import util_stft


# Utility functions
def l2norm(mat, keepdim=False):
    return torch.norm(mat, dim=-1, keepdim=keepdim)

def l1norm(mat, keepdim=False):
    return torch.norm(mat, dim=-1, keepdim=keepdim, p=1)


def _sanitize_wav(x, clip=1.0e3):
    """Keep SI-SNR differentiable while blocking inf/NaN (inf/inf → NaN in mag STFT)."""
    return torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip), -clip, clip)


def _finite_sisnr(utt_loss):
    utt_loss = torch.nan_to_num(utt_loss, nan=0.0, posinf=30.0, neginf=-30.0)
    return torch.clamp(utt_loss, min=-30, max=30)


def _wav_rms(x, eps=1.0e-10):
    return torch.sqrt(torch.mean(x * x, dim=-1) + eps)


def _inactive_target_mask(targets, rel=0.05, abs_rms=1.0e-4, eps=1.0e-10):
    """True where a PIT target is near-silent in this crop.

    Scale-invariant SI-SNR on a near-zero target is ill-conditioned
    (scale_factor ~ 1/||src||^2) and does not teach extra streams to shut off.
    ``rel`` is vs. the loudest target in the same example (default −26 dB).
    Returns (N, B) bool.
    """
    rms = torch.stack(
        [_wav_rms(t - torch.mean(t, dim=-1, keepdim=True), eps) for t in targets],
        dim=0,
    )
    peak = rms.max(dim=0).values
    thresh = torch.clamp(rel * peak, min=abs_rms)
    return rms < thresh.unsqueeze(0)


       
@logger_wraps()
class PIT_SISNR_mag(nn.Module):
    def __init__(self, scale_inv: bool, device: torch.device):
        super().__init__()
        self.device = device
        self.scale_inv = scale_inv
        self.stft = util_stft.STFT(frame_length=512, frame_shift=256, device=self.device, normalize=True)

    def forward(self, estims, targets, eps=1.0e-10, prior_idx=None):
        assert len(estims) == len(targets), "The number of estimated sources and target sources must be the same."
        n_spks = len(estims)

        def _SDR_loss(permute, batch_idx=None):
            loss_for_permute = []
            for s, t in enumerate(permute):
                est = _sanitize_wav(estims[s])
                src = _sanitize_wav(targets[t])

                # If batch_idx is provided, select specific batch samples
                if batch_idx is not None:
                    est = est[[batch_idx]]
                    src = src[[batch_idx]]

                est_zm = est - torch.mean(input=est, dim=-1, keepdim=True)
                src_zm = src - torch.mean(input=src, dim=-1, keepdim=True)
                src_zm_scale = src_zm
                if self.scale_inv:
                    scale_factor = torch.sum(est * src, dim=-1, keepdim=True) / (l2norm(l2norm(src, keepdim=True),keepdim=True)**2 + eps)
                    src_zm_scale = scale_factor * src_zm

                est_stft = self.stft(est_zm, cplx=True)
                src_stft = self.stft(src_zm_scale, cplx=True)
                est_mag = torch.sqrt(est_stft.real**2 + est_stft.imag**2 + eps)
                src_mag = torch.sqrt(src_stft.real**2 + src_stft.imag**2 + eps)

                utt_loss = - 20 * torch.log10(eps + l2norm(l2norm(src_mag)) / (l2norm(l2norm(est_mag - src_mag)) + eps))
                utt_loss = _finite_sisnr(utt_loss)
                
                loss_for_permute.append(utt_loss)
            return sum(loss_for_permute)/n_spks
        if prior_idx is not None:
            # Handle both single permutation and batch-wise permutations
            if isinstance(prior_idx, list) and len(prior_idx) > 0 and isinstance(prior_idx[0], list):
                # Batch-wise permutations: compute loss for each batch with its specific permutation
                batch_losses = [_SDR_loss(perm, batch_idx=b) for b, perm in enumerate(prior_idx)]
                min_perutt = torch.stack(batch_losses)
            else:
                # Single permutation for all batches
                min_perutt = _SDR_loss(prior_idx)
        else:
            pscore = torch.cat([_SDR_loss(p) for p in permutations(range(n_spks))])
            min_perutt, _ = torch.min(pscore, dim=0)

        return torch.mean(min_perutt)


@logger_wraps()
class PIT_SISNR_time(nn.Module):
    def __init__(
        self,
        scale_inv: bool,
        device: torch.device,
        inactive_rel: float = 0.05,
        inactive_abs: float = 1.0e-4,
    ):
        super().__init__()
        self.device = device
        self.scale_inv = scale_inv
        self.inactive_rel = float(inactive_rel)
        self.inactive_abs = float(inactive_abs)

    def _pair_loss(self, est, src, inactive_b, eps):
        est = _sanitize_wav(est)
        src = _sanitize_wav(src)
        est_zm = est - torch.mean(est, dim=-1, keepdim=True)
        src_zm = src - torch.mean(src, dim=-1, keepdim=True)
        src_zm_scale = src_zm
        if self.scale_inv:
            scale_factor = torch.sum(est_zm * src_zm, dim=-1, keepdim=True) / (
                l2norm(src_zm, keepdim=True) ** 2 + eps
            )
            src_zm_scale = scale_factor * src_zm
        sisnr_loss = -20 * torch.log10(
            eps + l2norm(src_zm_scale) / (l2norm(est_zm - src_zm_scale) + eps)
        )
        sisnr_loss = _finite_sisnr(sisnr_loss)
        # 0 dB when ||est|| equals the silence floor; loud extra streams → +20..+30.
        energy_loss = 20 * torch.log10(
            (_wav_rms(est_zm, eps) + eps) / (self.inactive_abs + eps)
        )
        energy_loss = _finite_sisnr(energy_loss)
        if inactive_b.dtype != torch.bool:
            inactive_b = inactive_b.bool()
        return torch.where(inactive_b, energy_loss, sisnr_loss)

    def forward(self, estims, targets, eps=1.0e-10, return_perm_idx=False, prior_idx=None):
        assert len(estims) == len(targets), "The number of estimated sources and target sources must be the same."
        n_spks = len(estims)
        inactive = _inactive_target_mask(
            targets, rel=self.inactive_rel, abs_rms=self.inactive_abs, eps=eps
        )

        def _SDR_loss(permute, batch_idx=None):
            loss_for_permute = []
            for s, t in enumerate(permute):
                est = estims[s]
                src = targets[t]
                inact = inactive[t]
                if batch_idx is not None:
                    est = est[[batch_idx]]
                    src = src[[batch_idx]]
                    inact = inact[[batch_idx]]
                loss_for_permute.append(self._pair_loss(est, src, inact, eps))
            return sum(loss_for_permute)/n_spks

        if prior_idx is not None:
            if isinstance(prior_idx, list) and len(prior_idx) > 0 and isinstance(prior_idx[0], list):
                batch_losses = [_SDR_loss(perm, batch_idx=b) for b, perm in enumerate(prior_idx)]
                min_perutt = torch.stack(batch_losses)
            else:
                min_perutt = _SDR_loss(prior_idx)
            loss = torch.mean(min_perutt)
            return (loss, prior_idx) if return_perm_idx else loss

        perms = list(permutations(range(n_spks)))
        # 5mix = 120 perms. Keep the search graph out of backward; only the
        # winning assignment is differentiated.
        with torch.no_grad():
            pscore = torch.stack([_SDR_loss(p) for p in perms])
            min_idx = torch.argmin(pscore, dim=0)
        if min_idx.dim() == 0 or min_idx.numel() == 1:
            best = list(perms[int(min_idx.reshape(-1)[0].item())])
            min_perutt = _SDR_loss(best)
            perm_out = best
        else:
            batch_indices = [list(perms[int(i.item())]) for i in min_idx]
            if all(p == batch_indices[0] for p in batch_indices):
                min_perutt = _SDR_loss(batch_indices[0])
            else:
                min_perutt = torch.stack(
                    [_SDR_loss(p, batch_idx=b) for b, p in enumerate(batch_indices)]
                )
            perm_out = batch_indices
        loss = torch.mean(min_perutt)
        return (loss, perm_out) if return_perm_idx else loss


def align_corr_by_perm(z_star, perm_idx):
    """Reorder target-order (B, N, ...) corr to stream order using PIT perm.

    perm[s] = target index matched to estimate stream s.
    """
    if z_star is None or perm_idx is None:
        return z_star
    if isinstance(perm_idx, list) and perm_idx and isinstance(perm_idx[0], list):
        out = []
        for b, perm in enumerate(perm_idx):
            idx = torch.as_tensor(perm, device=z_star.device)
            out.append(z_star[b : b + 1].index_select(1, idx))
        return torch.cat(out, dim=0)
    idx = torch.as_tensor(perm_idx, device=z_star.device)
    return z_star.index_select(1, idx)


def _speech_corr_mask(z_tgt, rel=0.05, abs_n=1.0e-4):
    """True on TF bins where ||r*|| is not near-silent.

    All-bin cosine treats (0, 0) as cosine 1, which inflated logged rxs_cos
    to ~0.45 while speech bins stayed near 0.
    """
    energy = z_tgt.pow(2).sum(dim=-1)
    peak = energy.amax(dim=(1, 2, 3), keepdim=True).clamp_min(abs_n * abs_n)
    return energy >= torch.clamp((rel * rel) * peak, min=abs_n * abs_n)


def _corr_mse_cos(pred, z_tgt):
    """Speech-bin MSE and cosine of last-dim r_xs vectors."""
    mse_map = (pred - z_tgt).pow(2).mean(dim=-1)
    cos_map = F.cosine_similarity(pred, z_tgt, dim=-1)
    tn = z_tgt.norm(dim=-1)
    pn = pred.norm(dim=-1)
    both0 = (pn < 1.0e-8) & (tn < 1.0e-8)
    cos_map = torch.where(both0, torch.ones_like(cos_map), torch.nan_to_num(cos_map, nan=0.0))
    mask = _speech_corr_mask(z_tgt).to(dtype=pred.dtype)
    if float(mask.sum().item()) < 1.0:
        mask = torch.ones_like(mask)
    denom = mask.sum().clamp_min(1.0)
    mse = (mse_map * mask).sum() / denom
    cos = (cos_map * mask).sum() / denom
    return mse, cos


def _pit_corr_perm(pred, z_star):
    """Assign oracle r* to streams by r-space PIT (not SI-SNR of Ŷ).

    At identity-filter init every Ŷ_k is the mixture, so waveform PIT is
    uninformative. Matching r̂ to r* in correlation space is well-defined as
    soon as decoder streams differ. S is used only as a loss target.
    """
    B, N = pred.shape[:2]
    identity = list(range(N))
    if N <= 1:
        return identity if B == 1 else [identity for _ in range(B)]
    perms = list(permutations(range(N)))
    batch = []
    with torch.no_grad():
        for b in range(B):
            p = pred[b : b + 1]
            best_v, best_p = None, identity
            for perm in perms:
                z_t = z_star[b : b + 1].index_select(1, torch.as_tensor(perm, device=z_star.device))
                mse, cos = _corr_mse_cos(p, z_t)
                v = float((mse + (1.0 - cos)).item())
                if best_v is None or v < best_v:
                    best_v, best_p = v, list(perm)
            batch.append(best_p)
    return batch[0] if B == 1 else batch


def recorr_rxs_loss(last_recorr, z_star, perm_idx, stage_weights, final_weight=1.0, plugin_weight=0.0):
    """Oracle r_xs loss: MSE + (1 - cosine) vs r-space-PIT r̄*.

    ``perm_idx`` from waveform SI-SNR is ignored: Ŷ permutation is not a
    trustworthy assignment while the filter is near identity. Alignment is
    computed from r̂ vs r* (loss only; r* is never a filter input). Cosine
    and MSE are speech-bin only. Unused stage heads stay in the DDP graph
    as ``0 * pred``. Writes ``rxs_mse`` / ``rxs_cos`` onto ``last_recorr``.
    """
    if last_recorr is None or z_star is None:
        return None
    r_final = last_recorr.get("rxs_final")
    if r_final is not None and r_final.shape[:2] == z_star.shape[:2]:
        perm_idx = _pit_corr_perm(r_final.detach(), z_star)
    z_tgt = align_corr_by_perm(z_star, perm_idx)
    terms = []
    weights = []
    mses = []
    coss = []
    graph_keep = z_tgt.new_zeros(())
    for i, pred in enumerate(last_recorr.get("rxs_stages") or []):
        if pred is None:
            continue
        w = float(stage_weights[i]) if i < len(stage_weights) else 0.0
        if w <= 0.0:
            graph_keep = graph_keep + pred.mean() * 0
            continue
        mse, cos = _corr_mse_cos(pred, z_tgt)
        terms.append(mse + (1.0 - cos))
        weights.append(w)
        mses.append(mse.detach())
        coss.append(cos.detach())
    if r_final is not None:
        if final_weight > 0.0:
            mse, cos = _corr_mse_cos(r_final, z_tgt)
            terms.append(mse + (1.0 - cos))
            weights.append(float(final_weight))
            mses.append(mse.detach())
            coss.append(cos.detach())
        else:
            graph_keep = graph_keep + r_final.mean() * 0
    plugin = last_recorr.get("rxs_plugin")
    if plugin is not None:
        if plugin_weight > 0.0:
            mse, cos = _corr_mse_cos(plugin, z_tgt)
            terms.append(mse + (1.0 - cos))
            weights.append(float(plugin_weight))
            mses.append(mse.detach())
            coss.append(cos.detach())
        else:
            graph_keep = graph_keep + plugin.mean() * 0
    if not terms:
        last_recorr["rxs_mse"] = 0.0
        last_recorr["rxs_cos"] = 0.0
        return graph_keep
    wsum = sum(weights)
    loss = sum(w * t for w, t in zip(weights, terms)) / max(wsum, 1.0e-8)
    last_recorr["rxs_mse"] = float(sum(mses) / max(len(mses), 1))
    last_recorr["rxs_cos"] = float(sum(coss) / max(len(coss), 1))
    last_recorr["rxs_perm"] = perm_idx
    return loss + graph_keep


@logger_wraps()
class PIT_SISNRi(nn.Module):
    def __init__(
        self,
        scale_inv: bool,
        device: torch.device,
        inactive_rel: float = 0.05,
        inactive_abs: float = 1.0e-4,
    ):
        super().__init__()
        self.device = device
        self.scale_inv = scale_inv
        self.inactive_rel = float(inactive_rel)
        self.inactive_abs = float(inactive_abs)
    
    def forward(self, estims, targets, input, eps=1.0e-20):
        assert len(estims) == len(targets), "The number of estimated sources and target sources must be the same."
        n_spks = len(estims)
        input_zm = input - torch.mean(input, dim=-1, keepdim=True)
        inactive = _inactive_target_mask(
            targets, rel=self.inactive_rel, abs_rms=self.inactive_abs, eps=eps
        )
        
        def _SDR_loss(permute):
            loss_for_permute = []
            for s, t in enumerate(permute):
                est = estims[s]
                src = targets[t]
                est_zm = est - torch.mean(est, dim=-1, keepdim=True)
                src_zm = src - torch.mean(src, dim=-1, keepdim=True)
                # Silent slots are not SI-SNRi; report 0 so the mean is not NaN/clamped junk.
                zero = est_zm.new_zeros(est_zm.shape[0])
                
                src_zm_s = src_zm
                if self.scale_inv:
                    factor = torch.sum(est_zm * src_zm, dim=-1, keepdim=True) / (l2norm(src_zm, keepdim=True)**2 + eps)
                    src_zm_s = factor * src_zm
                
                utt_loss_est = 20 * torch.log10(eps + l2norm(src_zm_s) / (l2norm(est_zm - src_zm_s) + eps))
                
                src_zm_x = src_zm
                if self.scale_inv:
                    src_zm_x = torch.sum(input_zm * src_zm, dim=-1, keepdim=True) / (l2norm(src_zm, keepdim=True)**2 + eps) * src_zm
                utt_loss_in = 20 * torch.log10(eps + l2norm(src_zm_x) / (l2norm(input_zm - src_zm_x) + eps))
                pair = utt_loss_est - utt_loss_in
                pair = torch.where(inactive[t], zero, pair)
                loss_for_permute.append(pair)
            return sum(loss_for_permute)/n_spks 
        
        pscore = torch.stack([_SDR_loss(p) for p in permutations(range(n_spks))],dim=0)
        max_perutt, max_idx = torch.max(pscore, dim=0)
        return torch.mean(max_perutt)
