#!/usr/bin/env python3
"""One-batch Recorr forward+backward on 1mix and 5mix (the smoke never covered these)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from sr_corrnet.models.SR_CorrNet_SS.dataset import MyDataset, _collate
from sr_corrnet.models.SR_CorrNet_SS.model import Model
from sr_corrnet.utils import util_system


def _one_item_dataset(cfg, sub_dir):
    d_dir = cfg["dataset"][sub_dir]["train"]
    scp_dir = cfg["dataset"]["scp_dir"]
    return MyDataset(
        cfg["dataset"],
        partition="train",
        wave_scp_srcs=[os.path.join(scp_dir, sub_dir, s) for s in d_dir["spk"]],
        wave_scp_srcs_reverb=None,
        wave_scp_mix=os.path.join(scp_dir, sub_dir, d_dir["mixture"]),
        wave_scp_noise=None,
        dynamic_mixing=False,
    )


def main():
    device = torch.device("cuda:0")
    yaml_path = ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr.yaml"
    cfg = util_system.parse_yaml(str(yaml_path))["config"]
    model = Model(**cfg["model"]).to(device)
    model.train()
    # Minimal engine bits for STFT + loss
    class A:
        engine_mode = "train"
        config = "1ch_aishell1mix_var_2_5spk_recorr.yaml"
    # Don't construct Engine (loads all data). Use STFT/loss directly.
    from sr_corrnet.utils import util_stft
    from sr_corrnet.models.SR_CorrNet_SS.loss import PIT_SISNR_time, PIT_SISNR_mag
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    stft = util_stft.STFT(**cfg["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**cfg["stft"], device=device, normalize=True)
    loss_fn = PIT_SISNR_time(scale_inv=True, device=device)
    loss_mag = PIT_SISNR_mag(scale_inv=True, device=device)

    for sub in ("1mix_both", "5mix_both"):
        print(f"\n=== {sub} ===", flush=True)
        ds = _one_item_dataset(cfg, sub)
        batch = _collate([ds[0]])
        mix = batch["mixture"]
        target = batch["target"]
        n_spks = batch["n_spks"].to(device)
        presence = batch["pres_label"].to(device)
        print(f"n_spks={int(n_spks[0])} mix={tuple(mix.shape)} n_tgt={len(target)}", flush=True)

        if mix.dim() == 2:
            mix_b = mix.unsqueeze(1)
        else:
            mix_b = mix.permute(0, 2, 1)
        mix_b = mix_b / mix_b.std(dim=-1, keepdim=True)
        mixture_stft = stft(mix_b.to(device), cplx=True)
        target_stft = [stft(t.to(device), cplx=True) for t in target]
        model_input = torch.cat([torch.real(mixture_stft), torch.imag(mixture_stft)], dim=1)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            estim, aux, pres = model(model_input, aux_loss=True, n_spks=n_spks)
            estim_src = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in estim]
            target_src = [istft(t, cplx=True) for t in target_stft]
            l_main, perm_idx = loss_fn(estim_src, target_src, return_perm_idx=True)
            l_aux = []
            for a in aux:
                a_src = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in a]
                l_aux.append(loss_fn(a_src, target_src, prior_idx=perm_idx))
            l_pres = bce(pres["logits"], presence)
            loss = l_main + 0.5 * (sum(l_aux) / len(l_aux)) + l_pres
            loss.backward()
            peak = torch.cuda.max_memory_allocated(device) / 1e9
            reserved = torch.cuda.max_memory_reserved(device) / 1e9
            print(f"OK  L_se={l_main.item():.3f}  peak_alloc={peak:.2f}GB peak_reserved={reserved:.2f}GB", flush=True)
            model.zero_grad(set_to_none=True)
        except Exception:
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
