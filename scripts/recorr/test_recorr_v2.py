#!/usr/bin/env python3
"""RecorrNet-v2 staged checks: identity, L_rxs, residual, stop-grad, few-step."""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from sr_corrnet.models.SR_CorrNet_SS.loss import PIT_SISNR_time, recorr_rxs_loss
from sr_corrnet.models.SR_CorrNet_SS.model import Model
from sr_corrnet.utils import util_stft, util_system
from sr_corrnet.utils.util_engine import (
    _fix_compiled_state_dict,
    _migrate_state_dict,
    create_dataloader_with_sampler,
    filter_compatible_state_dict,
)


def _model_cfg(name: str) -> dict:
    path = ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs" / name
    return util_system.parse_yaml(str(path))["config"]["model"]


def _load(model, ckpt, device):
    raw = torch.load(str(ckpt), map_location=device, weights_only=True)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    sd = _migrate_state_dict(_fix_compiled_state_dict(sd))
    sd, skipped = filter_compatible_state_dict(model, sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return missing, unexpected, skipped


def _max_diff(a, b) -> float:
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        if not a:
            return 0.0
        return max(_max_diff(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return float((a.float() - b.float()).abs().max().item())
    return 0.0 if a == b else float("inf")


def _v2_recorr():
    return {
        "enabled": True,
        "version": 2,
        "start_stage": 4,
        "film": False,
        "filter_residual": False,
        "pair_inject": True,
        "predict_rxs": True,
        "supervise_rxs": True,
        "supervise_mode": "last_only",
        "inactive_zero": True,
        "plugin_consistency": False,
        "plugin_stage_weight": 0.0,
        "detach_inject": True,
        "detach_rxs_head": True,
        "gate_r_bias": 0.0,
        "wiener_cond_filter": True,
        "smooth_frames": 12,
        "diag_load": 0.05,
        "teacher_force_steps": 0,
        "detach_r_filter": False,
        "plugin_from_est": True,
        "plugin_detach": True,
        "inject_after_steps": 0,
        "freeze_backbone": False,
    }


def test_identity(device, ckpt):
    print("\n=== stage 1: zero Recorr init is mixture pass-through (not SR w_nn) ===")
    cfg = _model_cfg("1ch_aishell1mix_var_2_5spk_clean_both.yaml")
    x = torch.randn(1, 2, 65, 125, device=device)
    n_spks = torch.tensor([2], device=device)

    base = Model(**cfg).to(device)
    _load(base, ckpt, device)
    base.eval()
    with torch.no_grad():
        y0, aux0, p0 = base(x, aux_loss=True, n_spks=n_spks)

    cfg_v2 = copy.deepcopy(cfg)
    cfg_v2["recorr"] = _v2_recorr()
    v2 = Model(**cfg_v2).to(device)
    missing, _, skipped = _load(v2, ckpt, device)
    assert v2.rxs_head is not None and v2.recorr_whead is not None
    assert v2.recorr_film_mod is None and v2.recorr_gate is None
    assert float(v2.recorr_whead.fc2.weight.abs().max()) == 0.0
    ire = int(v2.recorr_whead.identity_re)
    assert abs(float(v2.recorr_whead.fc2.bias[ire]) - 1.0) < 1e-6
    b = v2.recorr_whead.fc2.bias.detach().clone()
    b[ire] = 0
    assert float(b.abs().max()) == 0.0
    assert float(v2.rxs_head_final.net.weight.abs().max()) == 0.0
    v2.eval()
    with torch.no_grad():
        y1, aux1, p1 = v2(x, aux_loss=True, n_spks=n_spks)
        r_final = v2.last_recorr["rxs_final"]
        assert float(r_final.abs().max()) < 1e-6, "zero-init head must predict 0"
    # Applied filter is current-bin pass-through, not FilterEstimator.
    mix = torch.stack([x[:, :1], x[:, 1:]], dim=-1)  # B, 1, F, T, 2  (ref = ch0, 1ch)
    d_mix = max(_max_diff(yk, mix) for yk in y1)
    d_sr = _max_diff(y0, y1)
    d_aux = _max_diff(aux0, aux1)
    d_p = _max_diff(p0["logits"], p1["logits"])
    print(f"[identity] max|Y-mix|={d_mix:.3e} |Y-SR|={d_sr:.3e} Δaux={d_aux:.3e} Δpres={d_p:.3e} missing={len(missing)} skip={len(skipped)}")
    assert d_mix < 1e-5, "zero-init v2 must pass through the mixture, not silence"
    assert d_sr > 1e-3, "applied filter must not be SR-CorrNet w_nn"
    assert d_aux < 1e-5 and d_p < 1e-5, "SepRe aux / presence still identity"
    with torch.no_grad():
        v2.rxs_head_final.fc2.weight.normal_(0, 0.05)
        v2.rxs_head_final.fc2.bias.normal_(0, 0.05)
        y2, aux2, p2 = v2(x, aux_loss=True, n_spks=n_spks)
        assert float(v2.last_recorr["rxs_final"].abs().max()) > 1e-4
    d_r = _max_diff(y1, y2)
    print(f"[identity-nonzero-r] max|ΔY|={d_r:.3e} (filter last-layer weight still 0)")
    assert d_r < 1e-5, "nonzero r must not change Y while filter last-layer weight is 0"
    assert v2.rxs_stage_weights == [0.0, 0.0, 0.0, 1.0], v2.rxs_stage_weights
    assert v2.last_recorr.get("rxs_final_inj") is not None
    print("[identity] PASS")


def _one_batch(device, ckpt):
    yaml_path = ROOT / "sr_corrnet/models/SR_CorrNet_SS/configs/1ch_aishell1mix_var_2_5spk_recorr_v2.yaml"
    full = util_system.parse_yaml(str(yaml_path))["config"]
    cfg = copy.deepcopy(full["model"])
    model = Model(**cfg).to(device)
    _load(model, ckpt, device)
    stft = util_stft.STFT(**full["stft"], device=device, normalize=True)
    istft = util_stft.iSTFT(**full["stft"], device=device, normalize=True)
    from sr_corrnet.models.SR_CorrNet_SS.dataset import MyDataset, _collate

    d_dir = full["dataset"]["2mix_clean"]["train"]
    scp_dir = full["dataset"]["scp_dir"]
    ds = MyDataset(
        full["dataset"],
        partition="train",
        wave_scp_srcs=[os.path.join(scp_dir, "2mix_clean", s) for s in d_dir["spk"]],
        wave_scp_srcs_reverb=None,
        wave_scp_mix=os.path.join(scp_dir, "2mix_clean", d_dir["mixture"]),
        wave_scp_noise=None,
        dynamic_mixing=False,
    )
    batch = _collate([ds[0]])
    mix = batch["mixture"]
    target = batch["target"]
    n_spks = batch["n_spks"].to(device)
    mix_b = mix.unsqueeze(1) if mix.dim() == 2 else mix.permute(0, 2, 1)
    mix_b = mix_b / mix_b.std(dim=-1, keepdim=True).clamp_min(1e-6)
    mixture_stft = stft(mix_b.to(device), cplx=True)
    target_stft = [stft(t.to(device), cplx=True) for t in target]
    model_input = torch.cat([torch.real(mixture_stft), torch.imag(mixture_stft)], dim=1)
    return model, stft, istft, model_input, target_stft, n_spks


def test_rxs_and_stopgrad(device, ckpt):
    print("\n=== stage 2: L_rxs (cosine+MSE) + stop-grad into backbone ===")
    model, _, istft, model_input, target_stft, n_spks = _one_batch(device, ckpt)
    model.train()
    loss_fn = PIT_SISNR_time(scale_inv=True, device=device)
    estim, aux, pres = model(model_input, aux_loss=True, n_spks=n_spks)
    z_star = model.oracle_rxs(target_stft)
    assert z_star is not None and torch.isfinite(z_star).all()
    pack = model.last_recorr
    assert pack is not None and pack["rxs_final"] is not None
    assert pack["rxs_final"].shape[-1] == z_star.shape[-1]
    estim_src = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in estim]
    target_src = [istft(t, cplx=True) for t in target_stft]
    l_se, perm = loss_fn(estim_src, target_src, return_perm_idx=True)
    l_rxs = recorr_rxs_loss(
        pack, z_star, perm, model.rxs_stage_weights, model.rxs_final_weight, model.rxs_plugin_weight
    )
    assert l_rxs is not None and torch.isfinite(l_rxs)
    cos0 = float(pack["rxs_cos"])
    mse0 = float(pack["rxs_mse"])
    print(f"[oracle] L_se={l_se.item():.3f} L_rxs={l_rxs.item():.4f} mse={mse0:.4f} cos={cos0:.3f} (speech-bin)")
    assert mse0 > 0.02, "zero head should not already match z*"
    assert cos0 < 0.25, f"zero-init speech-bin cosine should be low, got {cos0:.3f}"

    model.zero_grad(set_to_none=True)
    l_rxs.backward()
    g_head = model.rxs_head_final.net.weight.grad
    assert g_head is not None and float(g_head.abs().sum()) > 0, "L_rxs did not reach rxs head"
    dec_grad = 0.0
    n_dec = 0
    for p in model.dec_block.parameters():
        if p.grad is not None:
            dec_grad += float(p.grad.abs().sum())
            n_dec += 1
    print(f"[stopgrad] |g_rxs|={float(g_head.abs().mean()):.3e} decoder_grad_sum={dec_grad:.3e} n_with_grad={n_dec}")
    assert dec_grad < 1e-8, "L_rxs leaked into decoder (detach_rxs_head failed)"
    print("[L_rxs / stop-grad] PASS")


def test_few_step(device, ckpt):
    print("\n=== stage 3: few-step L_rxs improves; residual can move ===")
    model, _, istft, model_input, target_stft, n_spks = _one_batch(device, ckpt)
    model.train()
    loss_fn = PIT_SISNR_time(scale_inv=True, device=device)
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("recorr_", "rxs_"))], "weight_decay": 1e-2},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("recorr_", "rxs_"))], "weight_decay": 0.0},
        ],
        lr=1e-4,
    )
    silent = [target_stft[0], torch.zeros_like(target_stft[1])]
    model(model_input, aux_loss=True, n_spks=n_spks)
    z_sil = model.oracle_rxs(silent)
    assert float(z_sil[:, 1].abs().max()) == 0.0
    print("[inactive] silent target r*=0 PASS")

    rows = []
    for step in range(8):
        opt.zero_grad(set_to_none=True)
        estim, aux, pres = model(model_input, aux_loss=True, n_spks=n_spks)
        estim_src = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in estim]
        target_src = [istft(t, cplx=True) for t in target_stft]
        l_se, perm = loss_fn(estim_src, target_src, return_perm_idx=True)
        z_star = model.oracle_rxs(target_stft)
        pack = model.last_recorr
        l_rxs = recorr_rxs_loss(
            pack, z_star, perm,
            model.rxs_stage_weights, model.rxs_final_weight, model.rxs_plugin_weight,
        )
        loss = l_se + 0.2 * l_rxs
        assert torch.isfinite(loss), f"non-finite at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        rows.append((l_se.item(), l_rxs.item(), float(pack["rxs_cos"]), float(pack["rxs_mse"])))
        print(
            f"  step {step}: L_se={rows[-1][0]:.3f} L_rxs={rows[-1][1]:.4f} "
            f"cos={rows[-1][2]:.3f} mse={rows[-1][3]:.4f} "
            f"|dw|={float(model.recorr_whead.fc2.weight.norm()):.3e}"
        )
    assert rows[-1][1] < rows[0][1] - 0.02, f"L_rxs did not drop: {rows[0][1]:.4f} -> {rows[-1][1]:.4f}"
    assert rows[-1][2] > rows[0][2] + 0.02, f"cosine did not rise: {rows[0][2]:.3f} -> {rows[-1][2]:.3f}"
    print("[few-step] PASS")


def test_rxs_head_learns(device, ckpt):
    """r̂-only: L_rxs must drive speech-bin cosine well above the old ~0.45 plateau.

    Backbone and filter frozen (no Ŷ change). Oracle r* is a loss target only.
    """
    print("\n=== stage 7: rxs-head-only L_rxs reaches high speech-bin cosine ===")
    model, _, istft, model_input, target_stft, n_spks = _one_batch(device, ckpt)
    model.train()
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("rxs_head")
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0
    )
    last_cos = None
    last_mse = None
    for step in range(80):
        opt.zero_grad(set_to_none=True)
        model(model_input, aux_loss=True, n_spks=n_spks)
        z_star = model.oracle_rxs(target_stft)
        pack = model.last_recorr
        l_rxs = recorr_rxs_loss(
            pack, z_star, None,
            model.rxs_stage_weights, model.rxs_final_weight, 0.0,
        )
        assert l_rxs is not None and torch.isfinite(l_rxs)
        l_rxs.backward()
        dec_grad = 0.0
        for p in model.dec_block.parameters():
            if p.grad is not None:
                dec_grad += float(p.grad.abs().sum())
        assert dec_grad < 1e-8, "L_rxs leaked into decoder during r̂-only train"
        opt.step()
        last_cos = float(pack["rxs_cos"])
        last_mse = float(pack["rxs_mse"])
        if step in (0, 19, 39, 79):
            print(f"  step {step}: L_rxs={float(l_rxs):.4f} speech_cos={last_cos:.3f} mse={last_mse:.4f}")
    print(f"[rxs-head-only] speech-bin cosine={last_cos:.3f} mse={last_mse:.4f} after 80 steps")
    assert last_cos > 0.70, (
        f"r̂ did not learn: speech-bin cosine {last_cos:.3f} (need >0.70). "
        "Do not start fine-tune."
    )
    model.eval()
    with torch.no_grad():
        model(model_input, aux_loss=False, n_spks=n_spks)
        z_star = model.oracle_rxs(target_stft)
        pack = model.last_recorr
        recorr_rxs_loss(
            pack, z_star, None,
            model.rxs_stage_weights, model.rxs_final_weight, 0.0,
        )
        eval_cos = float(pack["rxs_cos"])
    print(f"[rxs-head-only] eval speech-bin cosine={eval_cos:.3f}")
    assert eval_cos > 0.70, f"eval r̂ cosine {eval_cos:.3f} did not hold"
    for p in model.parameters():
        p.requires_grad = True
    print("[rxs-head-learns] PASS")


def test_fixed_valid_seed():
    print("\n=== stage 4: fixed valid subset is identical across epoch ids ===")
    class _DS(torch.utils.data.Dataset):
        def __init__(self, n=1000):
            self.n = n
            self.sample_weights = torch.ones(n)

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"i": int(i)}

    class _Loader:
        def __init__(self):
            self.dataset = _DS()
            self.collate_fn = lambda xs: xs

    def ids(epoch, seed):
        loader = create_dataloader_with_sampler(
            _Loader(), {"subset": True, "num_per_epoch": 512},
            {"batch_size": 512, "num_workers": 0, "pin_memory": False},
            epoch=epoch, subset_seed=seed,
        )
        batch = next(iter(loader))
        return tuple(int(r["i"]) for r in batch)

    a = ids(1, 17)
    b = ids(3, 17)
    c = ids(1, None)
    d = ids(3, None)
    assert set(a) == set(b), "valid_fixed_seed must ignore epoch"
    assert set(c) != set(d), "epoch seed should resample when subset_seed is None"
    assert len(set(a)) == 512, "without-replacement 512 unique ids"
    print("[fixed-valid] PASS")


def test_wiener_branch(device, ckpt):
    print("\n=== stage 6: direct w head (predicted r̂ + r(Ŷ0), no oracle S) beats mix; eval finite ===")
    model, _, istft, model_input, target_stft, n_spks = _one_batch(device, ckpt)
    model.train()
    model.recorr_teacher_force_steps = 0
    model._train_step = 0
    loss_fn = PIT_SISNR_time(scale_inv=True, device=device)

    def _lse():
        estim, _, _ = model(model_input, aux_loss=True, n_spks=n_spks)
        est = [istft(torch.complex(e[..., 0], e[..., 1]).squeeze(1), cplx=True) for e in estim]
        tgt = [istft(t, cplx=True) for t in target_stft]
        return loss_fn(est, tgt)

    with torch.no_grad():
        base = float(_lse())  # identity-tap init → mixture pass-through
        assert model.last_recorr.get("tf_used") is False

    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("recorr_whead.")
    opt = torch.optim.AdamW(model.recorr_whead.parameters(), lr=3e-3, weight_decay=0.0)
    last = None
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        l_se = _lse()
        assert model.last_recorr.get("tf_used") is False
        l_se.backward()
        opt.step()
        last = float(l_se)
    print(f"[direct-w] L_se mix={base:.3f} → w(r̂, r(Ŷ0))={last:.3f} after 40 head-only steps")
    assert last < base - 0.3, "direct filter head failed to improve on mixture pass-through without oracle r*"

    for p in model.parameters():
        p.requires_grad = True
    model.eval()
    with torch.no_grad():
        estim, _, _ = model(model_input, aux_loss=False, n_spks=n_spks)
    assert model.last_recorr.get("tf_used") is False
    assert model.last_recorr.get("plugin_used") is True
    assert all(torch.isfinite(e).all() for e in estim), "eval (prediction) path must be finite"
    print("[wiener-cond-filter] PASS")


def test_inject_after(device, ckpt):
    print("\n=== stage 5: inject_after_steps keeps SR identity until the threshold ===")
    cfg = _model_cfg("1ch_aishell1mix_var_2_5spk_clean_both.yaml")
    x = torch.randn(1, 2, 65, 125, device=device)
    n_spks = torch.tensor([2], device=device)

    cfg_v2 = copy.deepcopy(cfg)
    rec = _v2_recorr()
    # legacy FiLM mechanism check (the Wiener config keeps inject_after at 0)
    rec["film"] = True
    rec["wiener_cond_filter"] = False
    rec["inject_after_steps"] = 16000
    cfg_v2["recorr"] = rec
    v_clean = Model(**cfg_v2).to(device)
    v_scr = Model(**cfg_v2).to(device)
    _load(v_clean, ckpt, device)
    _load(v_scr, ckpt, device)
    with torch.no_grad():
        v_scr.recorr_film_mod.film.weight.normal_(0, 0.05)
        v_scr.recorr_film_mod.film.bias.normal_(0, 0.05)
        v_scr.rxs_head_final.fc2.weight.normal_(0, 0.05)

    def _fwd(model, step):
        model.train()
        model._train_step = step
        torch.manual_seed(123)
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(123)
        return model(x, aux_loss=True, n_spks=n_spks)[0]

    y_clean = _fwd(v_clean, 0)
    y_off = _fwd(v_scr, 0)
    d_off = _max_diff(y_clean, y_off)
    print(f"[inject-off scrambled film] max|ΔY|={d_off:.3e}")
    assert v_scr._inject_active() is False
    assert d_off < 1e-5, "inject-off must ignore scrambled FiLM"

    y_clean_on = _fwd(v_clean, 16000)
    y_on = _fwd(v_scr, 16000)
    d_on = _max_diff(y_clean_on, y_on)
    print(f"[inject-on scrambled film] max|ΔY|={d_on:.3e}")
    assert v_scr._inject_active() is True
    assert d_on > 1e-3, "inject-on with scrambled FiLM must change Y"
    print("[inject_after] PASS")


def main():
    device = "cuda:5" if torch.cuda.is_available() else "cpu"
    if len(sys.argv) > 1:
        device = sys.argv[1]
    ckpt = ROOT / "sr_corrnet/checkpoints/SS/1ch_WSJ_var_2_5spk/model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    print(f"device={device} ckpt={ckpt}")
    test_identity(device, ckpt)
    test_inject_after(device, ckpt)
    test_rxs_and_stopgrad(device, ckpt)
    test_few_step(device, ckpt)
    test_rxs_head_learns(device, ckpt)
    test_wiener_branch(device, ckpt)
    test_fixed_valid_seed()
    print("\nPASS RecorrNet-v2 staged smoke (identity, L_rxs, r̂-learns, wiener branch, fixed-512 seed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
