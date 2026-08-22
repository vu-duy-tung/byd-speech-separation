import torch
import warnings
warnings.filterwarnings('ignore')
import numpy as np

import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from sr_corrnet.utils.decorators import logger_wraps
from sr_corrnet.utils.decorators import logger_wraps
from .modules.module import (
    Encoder, TF_Block, FilterEstimator, CrossSpkBlock, FixedSplit, AttractorSplit,
    RecorrFiLM, FilterResidualGate, FilterPairResidualGate, RxsHead, PairCondFilterHead,
    scot_correlation, sanitize_corr, corr_flat_to_filter_layout, smooth_time_box,
    pack_hermitian,
)
from rotary_embedding_torch import RotaryEmbedding


# @logger_wraps()
class Model(nn.Module):
    def __init__(
                 self,
                 ref_ch: int,
                 taps_freq: list,
                 taps_frame: list,
                 d_model: int,
                 input_embedding: dict,
                 RoPE: dict,
                 multi_path_block: dict,
                 is_var_spks: bool,
                 spk_split: dict,
                 cross_spk: dict,
                 N_Enc: int,
                 N_Dec: int,
                 mask_estimator: dict,
                 apply_pos_enc: bool = True,
                 recorr: dict = None,
                 ):
        super().__init__()

        self.L_h, self.L_l = taps_freq[0], taps_freq[1]
        self.L_p, self.L_f = taps_frame[0], taps_frame[1]
        self.ref_ch = ref_ch
        self.encoder = Encoder(**input_embedding)
        rope = RotaryEmbedding(RoPE['d_model'] // RoPE['n_head'])
        self.enc_block = nn.Sequential(*[TF_Block(**multi_path_block, rope=rope) for _ in range(N_Enc)])
        self.dec_block = nn.Sequential(*[TF_Block(**multi_path_block, rope=rope) for _ in range(N_Dec)])
        self.dec_cs = nn.Sequential(*[CrossSpkBlock(**cross_spk) for _ in range(N_Dec)])
        self.is_var_spks = is_var_spks
        self.spk_split = AttractorSplit(**spk_split['varying']) if is_var_spks else FixedSplit(**spk_split['fixed'])
        self.filter_estim = FilterEstimator(**mask_estimator)
        self.filter_estim_aux = nn.ModuleList([FilterEstimator(**mask_estimator) for _ in range(N_Dec)])
        self.layernorm = nn.LayerNorm(d_model) if N_Dec > 0 else nn.Identity()
        self.apply_pos_enc = apply_pos_enc

        recorr = dict(recorr or {})
        self.recorr_enabled = bool(recorr.get("enabled", False))
        self.recorr_version = int(recorr.get("version", 1))
        self.recorr_start_stage = int(recorr.get("start_stage", 4 if self.recorr_version >= 2 else 2))  # 1-indexed decoder block
        self.recorr_film = bool(recorr.get("film", True))
        self.recorr_filter_residual = bool(recorr.get("filter_residual", True))
        self.recorr_pair_inject = bool(recorr.get("pair_inject", self.recorr_version >= 2))
        self.recorr_predict_rxs = bool(recorr.get("predict_rxs", self.recorr_version >= 2))
        self.recorr_supervise_rxs = bool(recorr.get("supervise_rxs", self.recorr_version >= 2))
        self.recorr_inactive_zero = bool(recorr.get("inactive_zero", True))
        self.recorr_plugin_consistency = bool(recorr.get("plugin_consistency", self.recorr_version >= 2))
        self.recorr_detach_inject = bool(recorr.get("detach_inject", True))
        self.recorr_detach_rxs_head = bool(recorr.get("detach_rxs_head", True))
        # 0 keeps identity while r_xs is nonzero; a nonzero bias injects a
        # half-learned residual into the pretrained filter from step 1.
        self.recorr_gate_r_bias = float(recorr.get("gate_r_bias", 0.0))
        self.recorr_inject_after_steps = int(recorr.get("inject_after_steps", 0) or 0)
        # Direct 9-tap filter from (h, r, D, R). Applied w is the head output,
        # not a residual on WSJ FilterEstimator and not mix-tap + bounded Δw.
        # Same observations as a linear Wiener; closed-form w is not an input.
        self.recorr_wiener_branch = bool(
            recorr.get("wiener_cond_filter", recorr.get("wiener_branch", False))
        )
        self.recorr_smooth_frames = int(recorr.get("smooth_frames", 12))
        self.recorr_diag_load = float(recorr.get("diag_load", 0.05))
        # Never swap oracle r* into the filter (eval cannot). L_rxs still
        # supervises r̂ vs r* — that is a loss, not an input.
        self.recorr_teacher_force_steps = int(recorr.get("teacher_force_steps", 0) or 0)
        self.recorr_detach_r_filter = bool(recorr.get("detach_r_filter", False))
        # Second pass at the *final* 9-tap filter only: r(Ŷ0) from Recorr's
        # own first-pass estimate. Not injected into decoder layers / FiLM.
        self.recorr_plugin_from_est = bool(recorr.get("plugin_from_est", True))
        self.recorr_plugin_detach = bool(recorr.get("plugin_detach", True))
        self._train_step = 0
        self.recorr_freeze_backbone = bool(recorr.get("freeze_backbone", False))
        self.recorr_supervise_mode = str(recorr.get("supervise_mode", "last_only" if self.recorr_version >= 2 else "ramp_injected"))
        self.recorr_film_mod = None
        self.recorr_gate = None
        self.recorr_whead = None
        self.rxs_head = None
        self.rxs_head_final = None
        self.last_recorr = None
        self._last_x_mf = None
        self._last_z_xx_flat = None
        self._last_z_xx_c = None
        self._last_xv = None
        self._last_diag = None
        self._last_R_pack = None
        self._last_stat_scale = None
        self._last_X_ref = None
        self._oracle_cache = None
        n_mics = int(input_embedding["num_mics"])
        self._recorr_num_mics = n_mics
        d_corr = 2 * n_mics * self.encoder.L_time * self.encoder.L_freq
        self._d_corr = d_corr
        if self.recorr_enabled:
            kernels = tuple(input_embedding.get("kernel_sizes", [3, 3]))
            if self.recorr_film:
                self.recorr_film_mod = RecorrFiLM(
                    d_model, d_corr, kernel_sizes=kernels, pair=self.recorr_pair_inject
                )
            if self.recorr_filter_residual:
                if self.recorr_version >= 2 and self.recorr_pair_inject:
                    self.recorr_gate = FilterPairResidualGate(
                        d_model, d_corr, g_r_bias=self.recorr_gate_r_bias
                    )
                else:
                    self.recorr_gate = FilterResidualGate(d_model)
            if self.recorr_wiener_branch:
                n_taps = d_corr // 2
                r_pack_dim = n_taps * n_taps  # Hermitian pack: L² reals
                self.recorr_whead = PairCondFilterHead(
                    d_model,
                    d_corr,
                    n_taps,
                    r_pack_dim,
                    num_mics=n_mics,
                    L_time=self.encoder.L_time,
                    L_h=self.L_h,
                    L_p=self.L_p,
                    ref_ch=int(self.ref_ch),
                )
            if self.recorr_predict_rxs:
                # Trace-normalized covariance targets can reach ~3 at strongly
                # dominated bins; SCOT-space targets are clamped to 2.
                scale = 3.0 if self.recorr_wiener_branch else 2.0
                self.rxs_head = nn.ModuleList(
                    [RxsHead(d_model, d_corr, out_scale=scale) for _ in range(N_Dec)]
                )
                self.rxs_head_final = RxsHead(d_model, d_corr, out_scale=scale)
        self.rxs_stage_weights, self.rxs_final_weight = self._rxs_stage_weights(N_Dec)
        self.rxs_plugin_weight = float(recorr.get("plugin_stage_weight", 0.25))

    def forward(self, x, aux_loss=False, n_spks=None, teacher_targets=None):
        # x : (B), 2M, F, T
        # teacher_targets : unused by the applied filter (no oracle S in Δw).
        # Engine still has target_stft after this call for L_rxs / oracle_rxs.

        # prepare input
        if len(x.shape) == 3: # When No Batch Dimension
            x = x.unsqueeze(0)
        x_r, x_i = x.chunk(2, dim=1)
        x = torch.complex(x_r,x_i)  # B, M, F, T
        x_mf = self._multiframe(x, L_p=self.L_p, L_f=self.L_f, L_h=self.L_h, L_l=self.L_l)  # B, L, M, F, T
        self._last_x_mf = x_mf
        self.last_recorr = None
        self._oracle_cache = None
        self._last_xv = None
        self._last_diag = None
        self._last_R_pack = None
        self._last_stat_scale = None
        if self.recorr_enabled and self.recorr_version >= 2:
            z_xx_flat, z_xx_c = self.encoder.get_correlation(
                x[:, self.ref_ch], x_mf, return_complex=True
            )
            z_xx_flat, z_xx_c = sanitize_corr(z_xx_flat, z_xx_c)
            self._last_z_xx_flat = z_xx_flat
            # B, T, F, L, M → B, M, L, F, T (same as w / r_c)
            self._last_z_xx_c = z_xx_c.permute(0, 4, 3, 2, 1).contiguous()
            if self.recorr_wiener_branch:
                with torch.no_grad():
                    self._prepare_wiener_stats(x[:, self.ref_ch], x_mf)
        else:
            self._last_z_xx_flat = None
            self._last_z_xx_c = None
        
        # input embedding & positional encoding
        x_enc = self.encoder(x[:, self.ref_ch], x_mf)
        B, T, F, C = x_enc.shape
        if self.apply_pos_enc:
            x_enc = x_enc + self.sinusoids(F, C).reshape(1, 1, F, C).to(x.device)

        # separation encoder
        if x_enc.requires_grad:
            x_enc = checkpoint(self.enc_block, x_enc, use_reentrant=False)
        else:
            x_enc = self.enc_block(x_enc)

        # speaker split
        if self.is_var_spks:
            x_sep, pres, spk_mask = self.spk_split(x_enc, n_spks)
            if pres["split_res"] is not None:
                m_res = self.filter_estim_aux[0](pres["split_res"])
                pres["split_res"] = [self.filtering(m_res_, x_mf) for m_res_ in m_res]  # silent output for residual
            if x_sep.shape[1] == 0:
                return [], [], {'logits':[], 'probs':[]}
        else:
            x_sep = self.spk_split(x_enc)
            pres, spk_mask = None, None
        x_sep = self.layernorm(x_sep)
            
        # reconstruction decoder
        compute_aux = bool(aux_loss)
        if spk_mask is not None:
            x_dec, aux_y, last_z_c = self.batch_wise_dec(x_sep, spk_mask, x_mf, compute_aux=compute_aux)
        else:
            x_dec, aux_y, last_z_c = self.decoder_forward(x_sep, x_mf, compute_aux=compute_aux)

        # filter
        m = self.filter_estim(x_dec) # B, M_o, M, W, F, T, N
        if self.recorr_enabled and self.recorr_wiener_branch and self.recorr_whead is not None:
            m = self._apply_pair_filter(m, x_dec)
        elif self.recorr_enabled and self.recorr_filter_residual and self.recorr_gate is not None:
            if self.recorr_version >= 2 and self.recorr_pair_inject:
                m = self._apply_filter_residual_v2(m, x_dec, last_z_c)
            else:
                m = self._apply_filter_residual(m, x_dec, x_mf, z_c=last_z_c)
        out = [self.filtering(m_, x_mf) for m_ in m]
        if self.recorr_enabled and self.recorr_version >= 2 and self.last_recorr is not None:
            if self.recorr_plugin_consistency:
                self.last_recorr["rxs_plugin"] = self.plugin_rxs(out)

        out_aux = aux_y if aux_loss else None

        return out, out_aux, pres

    def batch_wise_dec(self, x_sep, speaker_mask, x_mf=None, compute_aux=False):
        B = x_sep.shape[0]
        x_dec = []
        last_z_c = None
        aux_y_b = None
        for b in range(B):
            x_b = x_sep[b].unsqueeze(0)  # 1, N, T, F, C
            out_b = torch.zeros_like(x_b)
            active_idx = speaker_mask[b].nonzero(as_tuple=True)[0]
            if len(active_idx) > 0:
                x_mf_b = None if x_mf is None else x_mf[b:b+1]
                x_active, aux_y_b, last_z_c = self.decoder_forward(
                    x_b[:, active_idx], x_mf_b, compute_aux=compute_aux)
                out_b[:, active_idx] = x_active
            x_dec.append(out_b)
        x_dec = torch.cat(x_dec, dim=0)
        return x_dec, aux_y_b, last_z_c


    def decoder_forward(self, x, x_mf=None, compute_aux=False):
        B, N, T, F, C = x.shape
        aux_y = [] if compute_aux else None
        last_z_c = None
        start_i = max(self.recorr_start_stage - 1, 1)  # never inject at block 0
        use_film = (
            self.recorr_enabled and self.recorr_film
            and self.recorr_film_mod is not None and x_mf is not None
        )
        use_v2 = self.recorr_enabled and self.recorr_version >= 2 and self.recorr_predict_rxs
        rxs_stages = []
        z_xx_bn = None
        if use_v2 and self._last_z_xx_flat is not None:
            z_xx_bn = self._expand_z_xx(self._last_z_xx_flat, B, N)
        for i, (sha, cs) in enumerate(zip(self.dec_block, self.dec_cs)):
            need_film = use_film and i >= start_i
            y_i = None
            r_pred = None
            if use_v2:
                r_pred = self._predict_rxs(self.rxs_head[i], x, z_xx_bn)
                rxs_stages.append(r_pred)
            if compute_aux:
                m_aux = self.filter_estim_aux[i](x)
                y_i = [self.filtering(m_, x_mf) for m_ in m_aux]
                aux_y.append(y_i)
            elif need_film:
                # Eval/infer skip SepRe aux loss, but quiet-stream gating still
                # needs a Y preview. v1 already did this; v2 used to skip it and
                # inject r_xs on silent slots.
                with torch.no_grad():
                    m_aux = self.filter_estim_aux[i](x)
                    y_i = [self.filtering(m_, x_mf) for m_ in m_aux]
            if need_film:
                if use_v2:
                    r_use = self._maybe_detach(r_pred)
                    r_use = self._gate_quiet_pred(r_use, y_i)
                    z_flat = torch.cat([z_xx_bn, r_use], dim=-1) if self.recorr_pair_inject else r_use
                    last_z_c = corr_flat_to_filter_layout(r_use, self._recorr_num_mics)
                    x = self._maybe_inject(x, self.recorr_film_mod(x, z_flat))
                else:
                    with torch.no_grad():
                        z_flat, last_z_c = self._recorr_from_estimates(y_i, x_mf)
                    x = self._maybe_inject(x, self.recorr_film_mod(x, z_flat))
            def _tf_cs(h, _sha=sha, _cs=cs):
                _, n_, t_, f_, c_ = h.shape
                h = _sha(h.reshape(-1, t_, f_, c_)).reshape(-1, n_, t_, f_, c_)
                return _cs(h)
            if x.requires_grad:
                x = checkpoint(_tf_cs, x, use_reentrant=False)
            else:
                x = _tf_cs(x)
        r_final = None
        if use_v2:
            r_final = self._predict_rxs(self.rxs_head_final, x, z_xx_bn)
            # Loss sees the raw head; inject/residual see the quiet-gated copy.
            r_final_inj = self._gate_quiet_pred(r_final, y_i)
            last_z_c = corr_flat_to_filter_layout(
                self._maybe_detach(r_final_inj), self._recorr_num_mics
            )
            self.last_recorr = {
                "rxs_stages": rxs_stages,
                "rxs_final": r_final,
                "rxs_final_inj": r_final_inj,
                "rxs_plugin": None,
            }
        return x, aux_y, last_z_c

    def _rxs_stage_weights(self, n_dec):
        """Per-stage L_rxs weights.

        v1 (plugin SCOT, no z*) was slightly worse than SR-CorrNet: unsupervised
        z written into pretrained h. Rule: never inject r_xs without z* loss.
        last_only + start_stage=N_Dec: SepRe still trains every Ŷ; FiLM/residual
        only see a supervised last-stage r_xs. ramp_injected supervises every
        injected stage (use when start_stage < N_Dec). Final residual head
        always has weight 1.
        """
        start = max(int(self.recorr_start_stage), 1)
        mode = self.recorr_supervise_mode
        weights = []
        for i in range(n_dec):
            stage = i + 1
            if mode == "last_only":
                weights.append(1.0 if stage == n_dec else 0.0)
            elif mode == "all":
                weights.append(1.0)
            else:
                if stage < start:
                    weights.append(0.0)
                else:
                    span = max(n_dec - start + 1, 1)
                    weights.append((stage - start + 1) / span)
        return weights, 1.0

    def _inject_active(self):
        """FiLM/residual affect Y only after ``inject_after_steps`` train steps.

        Eval always applies them: they stay identity (zero film/gates) until
        those steps have actually updated the inject modules.
        """
        after = int(getattr(self, "recorr_inject_after_steps", 0) or 0)
        if after <= 0:
            return True
        if not self.training:
            return True
        return int(getattr(self, "_train_step", 0)) >= after

    def _maybe_inject(self, x, x_new):
        """Keep ``x_new`` in the graph (DDP) but leave ``x`` unchanged when inject is off."""
        if self._inject_active():
            return x_new
        return x + (x_new - x) * 0

    def _maybe_detach(self, x):
        return x.detach() if (x is not None and self.recorr_detach_inject) else x

    def _predict_rxs(self, head, h, z_xx):
        """r_xs from concat(h, z_xx). Stop-grad into backbone so L_rxs trains the head only."""
        if z_xx is None:
            z_xx = h.new_zeros(*h.shape[:-1], self._d_corr)
        z_in = z_xx.detach()
        h_in = h.detach() if self.recorr_detach_rxs_head else h
        return head(h_in, z_in)

    def _expand_z_xx(self, z_xx_flat, B, N):
        # z_xx_flat: B, T, F, 2ML
        return z_xx_flat.unsqueeze(1).expand(B, N, *z_xx_flat.shape[1:]).contiguous()

    def _gate_quiet_pred(self, r_flat, y_list, rel=0.05, abs_rms=1.0e-4):
        """Zero r_xs on near-silent streams so SCOT-like injection cannot re-mix."""
        if (not self.recorr_inactive_zero) or y_list is None:
            return r_flat
        rms = torch.stack(
            [(y.pow(2).mean(dim=(1, 2, 3, 4)) + 1.0e-12).sqrt() for y in y_list],
            dim=1,
        )
        peak = rms.max(dim=1, keepdim=True).values.clamp_min(abs_rms)
        alive = rms >= torch.clamp(rel * peak, min=abs_rms)
        return r_flat * alive.to(dtype=r_flat.dtype).reshape(r_flat.shape[0], r_flat.shape[1], 1, 1, 1)

    def recorr_trainable_prefixes(self):
        return ("recorr_film_mod", "recorr_gate", "recorr_whead", "rxs_head", "rxs_head_final")

    def apply_backbone_freeze(self):
        if not self.recorr_freeze_backbone:
            return 0
        keep = self.recorr_trainable_prefixes()
        n_train = 0
        for name, p in self.named_parameters():
            p.requires_grad = any(name == k or name.startswith(k + ".") for k in keep)
            n_train += int(p.requires_grad)
        return n_train

    def _prepare_wiener_stats(self, x_ref, x_mf):
        """Measured, smoothed mixture statistics — the same observations a
        bin-local linear Wiener would use.

        x_ref: B, F, T; x_mf: B, M, L, F, T. Stores (no_grad):
          _last_xv          B, ML, F, T
          _last_diag        B, T, F, ML     D/s, D_l = smooth(|x̃_l|²)
          _last_R_pack      B, T, F, (ML)²  Hermitian pack of R̄/s
          _last_stat_scale  B, F, T         s = mean_l D_l
          _last_X_ref       B, F, T

        Probe: (r_xs, center-column of R) does *not* determine a useful w.
        (R, r) does. We store diag and packed R, not a closed-form filter.
        """
        B, M, L, F, T = x_mf.shape
        xv = x_mf.permute(0, 2, 1, 3, 4).reshape(B, L * M, F, T)
        diag = smooth_time_box(xv.abs().pow(2), self.recorr_smooth_frames)
        s = diag.mean(dim=1).clamp_min(1.0e-8)
        d_hat = (diag / s.unsqueeze(1)).clamp(0.0, 8.0)
        R = torch.einsum("bift,bjft->bijft", xv.conj(), xv)
        R = smooth_time_box(R, self.recorr_smooth_frames) / s.unsqueeze(1).unsqueeze(1)
        R = torch.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
        self._last_xv = xv
        self._last_diag = d_hat.permute(0, 3, 2, 1).contiguous()
        self._last_R_pack = pack_hermitian(R).clamp(-8.0, 8.0)
        self._last_stat_scale = s
        self._last_X_ref = x_ref

    def _teacher_force_prob(self):
        steps = self.recorr_teacher_force_steps
        if steps <= 0 or not self.training:
            return 0.0
        return max(0.0, 1.0 - float(self._train_step) / float(steps))

    def _align_teacher(self, z_star, teacher_targets, aux_y):
        """Assign oracle statistics (target order) to decoder streams.

        The loss PIT runs after the forward, so alignment here uses the last
        SepRe aux estimates: magnitude cosine + exact perm search (N ≤ 5).
        """
        B, N = z_star.shape[:2]
        if not aux_y or len(aux_y[-1]) != N or len(teacher_targets) != N:
            return z_star
        from itertools import permutations
        with torch.no_grad():
            est = torch.stack(
                [torch.sqrt(e[..., 0] ** 2 + e[..., 1] ** 2)[:, 0] for e in aux_y[-1]],
                dim=1,
            )  # B, N, F, T
            tgt = torch.stack(
                [t.abs().to(est.device) for t in teacher_targets], dim=1
            )
            e = est.flatten(2)
            e = e / e.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
            t = tgt.flatten(2)
            t = t / t.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
            sim = torch.einsum("bkd,bjd->bkj", e, t)
            out = torch.empty_like(z_star)
            perms = list(permutations(range(N)))
            for b in range(B):
                best_v, best_p = None, perms[0]
                for p in perms:
                    v = sum(float(sim[b, k, p[k]]) for k in range(N))
                    if best_v is None or v > best_v:
                        best_v, best_p = v, p
                for k in range(N):
                    out[b, k] = z_star[b, best_p[k]]
        return out

    def _assemble_direct_filter(self, m_list, w_layout):
        """Applied w is the head output. FilterEstimator is ×0 (DDP only)."""
        out = []
        for k, m_k in enumerate(m_list):
            out.append(m_k * 0 + w_layout[:, k].unsqueeze(1))
        return out

    def _rxs_from_y(self, y_list):
        """r(Ŷ)=smooth(x̃* Ŷ)/s. Mixture + own estimate — valid at inference.

        Not oracle S. Not an intermediate decoder / SepRe FilterEstimator Ŷ.
        """
        if self._last_xv is None or not y_list:
            return None
        ys = torch.stack([self._est_to_ref_complex(y) for y in y_list], dim=1)
        B, N, F, T = ys.shape
        r_inst = torch.einsum("bnft,bift->bnfit", ys, self._last_xv.conj())
        r = smooth_time_box(r_inst, self.recorr_smooth_frames)
        r = r / self._last_stat_scale.unsqueeze(1).unsqueeze(3)
        r = r.permute(0, 1, 4, 2, 3).contiguous()
        z = torch.view_as_real(r).reshape(B, N, T, F, -1)
        return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).clamp(-3.0, 3.0)

    def _apply_pair_filter(self, m_list, x_dec):
        """Final-filter two-pass. Decoder layers are not modified.

        Pass 1: w(h, r̂, D, R) with predicted r̂ (no oracle S).
        Pass 2: r(Ŷ0) from Recorr's own Ŷ0, detached as an observation, then
        w(h, r(Ŷ0), D, R). Applied w is the head output, not w_nn + Δw.
        """
        if (
            self.last_recorr is None
            or self._last_diag is None
            or self._last_R_pack is None
        ):
            return m_list
        r_hat = self.last_recorr.get("rxs_final_inj")
        if r_hat is None:
            r_hat = self.last_recorr.get("rxs_final")
        if r_hat is None:
            return m_list
        B, N = x_dec.shape[:2]
        d = self._expand_z_xx(self._last_diag, B, N)
        r_pack = self._expand_z_xx(self._last_R_pack, B, N)
        detach_r = bool(self.recorr_detach_r_filter)
        w1 = corr_flat_to_filter_layout(
            self.recorr_whead(x_dec, r_hat, d, r_pack, detach_r=detach_r),
            self._recorr_num_mics,
        )
        w1 = self._assemble_direct_filter(m_list, w1)
        y0 = [self.filtering(w, self._last_x_mf) for w in w1]
        self.last_recorr["est_pass1"] = y0
        self.last_recorr["tf_used"] = False
        self.last_recorr["plugin_used"] = False
        if not self.recorr_plugin_from_est:
            if self._inject_active():
                return w1
            return [m0 + (m1 - m0) * 0 for m0, m1 in zip(m_list, w1)]
        r_plug = self._rxs_from_y(y0)
        r_plug = self._gate_quiet_pred(r_plug, y0)
        self.last_recorr["rxs_plugin"] = r_plug
        if self.recorr_plugin_detach and r_plug is not None:
            r_plug = r_plug.detach()
        if r_plug is None:
            out = w1
        else:
            w2 = corr_flat_to_filter_layout(
                self.recorr_whead(x_dec, r_plug, d, r_pack, detach_r=True),
                self._recorr_num_mics,
            )
            out = self._assemble_direct_filter(m_list, w2)
            self.last_recorr["plugin_used"] = True
        if self._inject_active():
            return out
        return [m0 + (m1 - m0) * 0 for m0, m1 in zip(m_list, out)]

    def oracle_rxs(self, target_stft):
        """Oracle statistic in the space the head predicts.

        r̂* = smooth(x̃* S) / s, s = mean_l smooth(|x̃_l|²) — a smoothed,
        scale-normalized cross-covariance. Instantaneous SCOT is rank-1 and
        almost invertible to S (unlearnable per-bin noise). Legacy film-only
        configs fall back to SCOT. Silent stems → 0. Cached per forward.
        """
        if self._oracle_cache is not None:
            return self._oracle_cache
        if self.recorr_wiener_branch and self._last_xv is not None:
            ys = torch.stack([t.to(self._last_xv.device) for t in target_stft], dim=1)
            B, N, F, T = ys.shape
            with torch.no_grad():
                # Targets arrive in raw units while the mixture (and x̃, R̄) was
                # std-normalized by the engine. Rescale S so Σ_k S_k matches the
                # mixture the statistics were measured from — otherwise r̄/s
                # carries an arbitrary per-utterance scale.
                num = self._last_X_ref.abs().pow(2).sum(dim=(-2, -1)).sqrt()
                den = ys.sum(dim=1).abs().pow(2).sum(dim=(-2, -1)).sqrt().clamp_min(1.0e-8)
                ys = ys * (num / den).reshape(B, 1, 1, 1)
                r_inst = torch.einsum(
                    "bnft,bift->bnfit", ys, self._last_xv.conj()
                )  # B, N, F, ML, T
                r = smooth_time_box(r_inst, self.recorr_smooth_frames)
                r = r / self._last_stat_scale.unsqueeze(1).unsqueeze(3)
                r = r.permute(0, 1, 4, 2, 3).contiguous()  # B, N, T, F, ML
                z_flat = torch.view_as_real(r).reshape(B, N, T, F, -1)
                z_flat = torch.nan_to_num(
                    z_flat, nan=0.0, posinf=0.0, neginf=0.0
                ).clamp(-3.0, 3.0)
                if self.recorr_inactive_zero:
                    rms = (ys.abs().pow(2).mean(dim=(-2, -1)) + 1.0e-12).sqrt()
                    peak = rms.max(dim=1, keepdim=True).values.clamp_min(1.0e-4)
                    dead = rms < torch.clamp(0.05 * peak, min=1.0e-4)
                    z_flat = z_flat.masked_fill(dead.reshape(B, N, 1, 1, 1), 0.0)
            self._oracle_cache = z_flat
            return z_flat
        return self._oracle_rxs_scot(target_stft)

    def _oracle_rxs_scot(self, target_stft):
        """z* = SCOT(S_k, x̃) in target-list order. Silent stems → 0."""
        if self._last_x_mf is None:
            return None
        ys = torch.stack([t.to(self._last_x_mf.device) for t in target_stft], dim=1)
        B, N, F, T = ys.shape
        y_flat = ys.reshape(B * N, F, T)
        mf = self._last_x_mf.unsqueeze(1).expand(B, N, *self._last_x_mf.shape[1:])
        mf = mf.reshape(B * N, *self._last_x_mf.shape[1:])
        with torch.no_grad():
            z_flat, _ = scot_correlation(y_flat, mf, return_complex=True)
            z_flat = sanitize_corr(z_flat.reshape(B, N, T, F, -1))
            if self.recorr_inactive_zero:
                rms = (ys.abs().pow(2).mean(dim=(-2, -1)) + 1.0e-12).sqrt()
                peak = rms.max(dim=1, keepdim=True).values.clamp_min(1.0e-4)
                dead = rms < torch.clamp(0.05 * peak, min=1.0e-4)
                z_flat = z_flat.masked_fill(dead.reshape(B, N, 1, 1, 1), 0.0)
        return z_flat

    def plugin_rxs(self, y_list):
        """Differentiable SCOT(Ŷ_k, x̃) for optional consistency on the final estimate."""
        if self._last_x_mf is None or not y_list:
            return None
        y_ref = torch.stack([self._est_to_ref_complex(y) for y in y_list], dim=1)
        B, N, F, T = y_ref.shape
        y_flat = y_ref.reshape(B * N, F, T)
        mf = self._last_x_mf.detach().unsqueeze(1).expand(B, N, *self._last_x_mf.shape[1:])
        mf = mf.reshape(B * N, *self._last_x_mf.shape[1:])
        z_flat, _ = scot_correlation(y_flat, mf, return_complex=True)
        return sanitize_corr(z_flat.reshape(B, N, T, F, -1))

    def _est_to_ref_complex(self, y):
        """filtering() output (B, M_o, F, T, 2) → reference-channel complex (B, F, T)."""
        yc = torch.complex(y[..., 0], y[..., 1])
        if yc.shape[1] == 1:
            return yc[:, 0]
        return yc[:, self.ref_ch]

    def _recorr_from_estimates(self, y_list, x_mf):
        """SCOT(Ŷ_k, x̃) per speaker. Returns (z_flat, z_complex).

        z_flat:    B, N, T, F, 2ML
        z_complex: B, N, M, L, F, T
        """
        y_ref = torch.stack([self._est_to_ref_complex(y) for y in y_list], dim=1)  # B, N, F, T
        B, N, F, T = y_ref.shape
        y_flat = y_ref.reshape(B * N, F, T)
        mf = x_mf.unsqueeze(1).expand(B, N, *x_mf.shape[1:])
        mf = mf.reshape(B * N, *x_mf.shape[1:])
        z_flat, z_c = self.encoder.get_correlation(y_flat, mf, return_complex=True)
        # z_c: BN, T, F, L, M
        _, _, _, L, M = z_c.shape
        z_flat = z_flat.reshape(B, N, T, F, -1)
        z_c = z_c.reshape(B, N, T, F, L, M).permute(0, 1, 5, 4, 3, 2).contiguous()
        return sanitize_corr(z_flat, z_c)

    def _apply_filter_residual(self, m_list, x_dec, x_mf, z_c=None):
        """w ← w_nn + g ⊙ z, with g tanh-bounded and zero-init."""
        if z_c is None:
            y_preview = [self.filtering(m_, x_mf) for m_ in m_list]
            _, z_c = self._recorr_from_estimates(y_preview, x_mf)  # B, N, M, L, F, T
        g = self.recorr_gate(x_dec)  # B, N, T, F
        g = g.permute(0, 1, 3, 2).unsqueeze(2).unsqueeze(3)  # B, N, 1, 1, F, T
        delta = g * z_c  # B, N, M, L, F, T
        out = []
        for k, m_k in enumerate(m_list):
            out.append(m_k + delta[:, k].unsqueeze(1))
        if self._inject_active():
            return out
        return [m + (n - m) * 0 for m, n in zip(m_list, out)]

    def _apply_filter_residual_v2(self, m_list, x_dec, r_c):
        """w ← w_nn + g_r ⊙ r_xs + g_x ⊙ z_xx. Gates see (h, r_xs, z_xx)."""
        r_flat = None
        if self.last_recorr is not None:
            r_flat = self.last_recorr.get("rxs_final_inj")
            if r_flat is None:
                r_flat = self.last_recorr.get("rxs_final")
        if r_flat is None or self._last_z_xx_flat is None or self._last_z_xx_c is None:
            return m_list
        B, N = x_dec.shape[:2]
        z_xx_flat = self._expand_z_xx(self._last_z_xx_flat, B, N)
        g_r, g_x = self.recorr_gate(x_dec, r_flat, z_xx_flat)
        g_r = g_r.permute(0, 1, 3, 2).unsqueeze(2).unsqueeze(3)
        g_x = g_x.permute(0, 1, 3, 2).unsqueeze(2).unsqueeze(3)
        r_use = self._maybe_detach(r_flat)
        r_c = corr_flat_to_filter_layout(r_use, self._recorr_num_mics)
        z_xx = self._last_z_xx_c.unsqueeze(1).expand_as(r_c)
        delta = g_r * r_c + g_x * z_xx
        out = []
        for k, m_k in enumerate(m_list):
            out.append(m_k + delta[:, k].unsqueeze(1))
        if self._inject_active():
            return out
        return [m + (n - m) * 0 for m, n in zip(m_list, out)]

    def sinusoids(self, length, channels, max_timescale=10000):
        """Returns sinusoids for positional embedding"""
        assert channels % 2 == 0
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)    


    def _multiframe(self, x, L_p, L_f, L_h, L_l):
        # x: B, M, F, T
        L_time = L_p + L_f + 1
        L_freq = L_h + L_l + 1
        B, M, F, T = x.shape
        x_pad = nn.functional.pad(x, (L_p, L_f, L_h, L_l)) # left, right (Time), top, bottom (Freq)
        windows = x_pad.unfold(dimension=2, size=L_freq, step=1) # B, M, F, T, L_freq
        windows = windows.unfold(dimension=3, size=L_time, step=1) # B, M, F, T, L_freq, L_time
        x_mf = windows.reshape(B, M, F, T, L_time*L_freq).permute(0, 1, 4, 2, 3) # B, M, L(L_time*L_freq), F, T
        return x_mf  # B, M, L, F, T


    def filtering(self, filt, mixture):
        # filt : B, M_o, M, L, F, T
        # mixture : B, M, L, F, T
        out = (mixture.unsqueeze(1) * filt).sum(dim=(2, 3))  # (B, M_o, F, T)
        out = torch.stack([torch.real(out), torch.imag(out)], dim=-1)
        return torch.nan_to_num(out, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    

if __name__ == "__main__":
    import os
    from sr_corrnet.utils import util_system
    from ptflops import get_model_complexity_info
    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs/1ch_WSJ_fix_2spk.yaml")
    yaml_dict = util_system.parse_yaml(yaml_path)
    wandb_run = util_system.wandb_setup(yaml_dict)
    config = wandb_run.config
    
    nnet = Model(**config["model"])
    
    MACs_ptflops, params_ptflops = get_model_complexity_info(nnet, (125,257,14,), print_per_layer_stat=False, verbose=False) # (num_samples,)
    MACs_ptflops, params_ptflops = MACs_ptflops.replace(" MMac", ""), params_ptflops.replace(" M", "")
    logger.info(f"ptflops: MACs: {MACs_ptflops}, Params: {params_ptflops}")


