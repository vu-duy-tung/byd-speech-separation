import torch
import warnings
warnings.filterwarnings('ignore')

import torch.nn as nn
import numpy as np

from sr_corrnet.utils.decorators import logger_wraps
from .network import TransBlock, TransDecoderBlock, CS_TransBlock



class Encoder(nn.Module):
    def __init__(self, d_model: int, kernel_sizes: list, num_mics: int, taps_freq: list, taps_frame: list):
        super().__init__()

        self.L_p, self.L_f = taps_frame[0], taps_frame[1]
        self.L_h, self.L_l = taps_freq[0], taps_freq[1]
        self.L_time = self.L_p + self.L_f + 1 
        self.L_freq = self.L_h + self.L_l + 1
        d_input = 2*(num_mics*self.L_time*self.L_freq)

        self.embed = nn.Sequential(
                                    nn.Conv2d(d_input, 4*d_model, kernel_size=kernel_sizes[0], padding=kernel_sizes[0]//2),
                                    nn.SiLU(),
                                    nn.Conv2d(4*d_model, d_model, kernel_size=kernel_sizes[1], padding=kernel_sizes[1]//2),
                                    )
        self.layer_norm = nn.RMSNorm(d_model)
        
    def forward(self, x: torch.tensor, x_mf: torch.tensor):

        h = self.get_correlation(x, x_mf) # B, T, F, C
        h = h.permute(0, 3, 1, 2) # B, C, T, F
        h = self.embed(h)
        h = h.permute(0, 2, 3, 1) # B, T, F, C'

        h = self.layer_norm(h)

        return h

    @torch.no_grad()
    def get_correlation(self, x, x_mf, return_complex=False):
        return scot_correlation(x, x_mf, return_complex=return_complex)


def scot_correlation(x, x_mf, return_complex=False):
    """SCOT(x, x̃). Differentiable; Encoder.get_correlation wraps this in no_grad.

    x : B, F, T
    x_mf : B, M, L, F, T
    corr_flat : B, T, F, 2ML
    corr : B, T, F, L, M
    """
    x_rms = torch.sqrt(torch.mean(x.abs() ** 2, dim=2, keepdim=True) + 1.0e-12)
    x = x / x_rms
    x_mf = x_mf / x_rms.reshape(x.shape[0], 1, 1, -1, 1)
    x_abs = x.abs()
    x_mf_abs = x_mf.abs()
    corr = torch.einsum("...ft,...mlft->...tflm", x, x_mf.conj())
    scot = torch.einsum("...ft,...mlft->...tflm", x_abs, x_mf_abs)
    corr = corr / torch.sqrt(scot + 1.0e-12)
    B, T, F = corr.shape[:3]
    corr_flat = torch.view_as_real(corr).reshape(B, T, F, -1)
    if return_complex:
        return corr_flat, corr
    return corr_flat


def sanitize_corr(z_flat, z_c=None):
    """Clamp SCOT-space tensors so FiLM/gate cannot see NaN/Inf."""
    z_flat = torch.nan_to_num(z_flat, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0)
    if z_c is None:
        return z_flat
    z_c = torch.complex(
        torch.nan_to_num(z_c.real, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0),
        torch.nan_to_num(z_c.imag, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0),
    )
    return z_flat, z_c


def corr_flat_to_filter_layout(z_flat, num_mics):
    """B, N, T, F, 2ML → complex B, N, M, L, F, T (same layout as w)."""
    B, N, T, F, two_ml = z_flat.shape
    ml = two_ml // 2
    z = torch.view_as_complex(z_flat.reshape(B, N, T, F, ml, 2))
    L = ml // num_mics
    z = z.reshape(B, N, T, F, L, num_mics).permute(0, 1, 5, 4, 3, 2).contiguous()
    return z


def smooth_time_box(x, half):
    """Centered box average over the last (time) axis; complex-safe. half=0 → identity.

    Turns instantaneous rank-1 outer products into expectation-style statistics
    (the analogue of PSD recursive averaging in classical multi-frame Wiener).
    """
    if half <= 0:
        return x
    T = x.shape[-1]
    csum = torch.cat([torch.zeros_like(x[..., :1]), x.cumsum(dim=-1)], dim=-1)
    idx = torch.arange(T, device=x.device)
    hi = torch.clamp(idx + half + 1, max=T)
    lo = torch.clamp(idx - half, min=0)
    denom = (hi - lo).to(x.real.dtype if x.is_complex() else x.dtype)
    return (csum[..., hi] - csum[..., lo]) / denom


def identity_tap_real_index(num_mics, L_time, L_h, L_p, ref_ch=0):
    """Flat real index of the current-bin (identity) tap.

    Matches ``corr_flat_to_filter_layout``: complex layout is (L, M) with
    ``center_L = L_h * L_time + L_p``.
    """
    center_L = int(L_h) * int(L_time) + int(L_p)
    cidx = center_L * int(num_mics) + int(ref_ch)
    return 2 * cidx


def pack_hermitian(R):
    """Independent coords of a Hermitian matrix, as a real vector.

    R: B, L, L, F, T complex → B, T, F, L²
    (diagonal real, then upper-triangle real/imag). The MSE-optimal linear
    filter is a function of (R, r_xs); RecorrNet previously stored only the
    center column of R, which does not determine a useful w.
    """
    L = R.shape[1]
    Rt = R.permute(0, 4, 3, 1, 2).contiguous()  # B, T, F, L, L
    diag = Rt.diagonal(dim1=-2, dim2=-1).real
    idx_i, idx_j = torch.triu_indices(L, L, offset=1, device=R.device)
    off = torch.view_as_real(Rt[..., idx_i, idx_j]).flatten(-2)
    return torch.cat([diag, off], dim=-1)


def filter_list_to_flat(m_list, num_mics):
    """List of complex B, M_o, M, L, F, T → B, N, T, F, 2ML (corr-flat layout)."""
    parts = []
    for m_k in m_list:
        w = m_k[:, 0]  # B, M, L, F, T
        B, M, L, F, T = w.shape
        w = w.permute(0, 2, 1, 3, 4).reshape(B, L * M, F, T).permute(0, 3, 2, 1)
        parts.append(torch.view_as_real(w.contiguous()).reshape(B, T, F, -1))
    return torch.stack(parts, dim=1)


class CrossSpkBlock(nn.Module):
    def __init__(self, d_model, d_hidden, n_head, dropout_rate):
        super().__init__()
        self.block = CS_TransBlock(d_model, d_hidden, n_head, dropout_rate)
        
    def forward(self, x: torch.tensor, speaker_mask=None):
        
        '''
        input : B, T, F, C
        output : B, T, F, C
        '''
        B, N, T, F, C = x.shape
        x = x.permute(0,2,3,1,4).reshape(B*T*F, N, C)
        x = self.block(x)
            
        x = x.reshape(B, T, F, N, C).permute(0,3,1,2,4)
            
        return x


class TF_Block(nn.Module):

    def __init__(self, channel_module: dict,  spectral_module: dict, rope):
        """Construct an EncoderLayer object."""
        super(TF_Block, self).__init__()

        class FreqModule(nn.Module):

            def __init__(self, d_model: int, d_hidden: int, n_head: int, kernel_size: int, dropout_rate: float, rope):
                super().__init__()

                self.block = TransBlock(d_model, d_hidden, n_head, kernel_size, dropout_rate, rope)

            def forward(self, x: torch.tensor):
                '''
                input : B, T, F, C
                output : B, T, F, C
                '''
                
                B, T, F, C = x.shape
                x = x.reshape(B*T, F, C)
                x = self.block(x)
                x = x.reshape(B, T, F, C)
                
                return x

        class TimeModule(nn.Module):
            def __init__(self, d_model: int, d_hidden: int, n_head: int, kernel_size: int, dropout_rate: float, rope):
                super().__init__()

                self.block = TransBlock(d_model, d_hidden, n_head, kernel_size, dropout_rate, rope)

            def forward(self, x: torch.tensor):
                '''
                input : B, T, F, C
                output : B, T, F, C
                '''
                B, T, F, C = x.shape
                x = x.permute(0, 2, 1, 3) #* B, F, T, C
                x = x.reshape(B*F, T, C)
                x = self.block(x)
                x = x.reshape(B, F, T, C)
                x = x.permute(0, 2, 1, 3) #* B, T, F, C
                
                return x

        self.freq_block = FreqModule(**spectral_module, rope=rope)
        self.time_block = TimeModule(**channel_module, rope=rope)


    def forward(self, x: torch.tensor):
        x = self.freq_block(x)
        x = self.time_block(x)
        
        return x


class FixedSplit(nn.Module):
    def __init__(self, d_model, max_n_spks):
        super().__init__()
        self.spk_split = nn.Sequential(nn.Linear(d_model, max_n_spks*d_model*4),
                                       nn.SiLU(),
                                       nn.Linear(max_n_spks*d_model*4, max_n_spks*d_model))
        self.max_n_spks = max_n_spks

    def forward(self,x):
        B, T, F, C = x.shape
        x = self.spk_split(x)  # B*T, F, NC
        x = x.reshape(B, T, F, C, self.max_n_spks) # B, T, F, C, N
        x = x.permute(0, 4, 1, 2, 3) # B, N, T, F, C
        return x
    
    
    
class AttractorSplit(nn.Module):
    def __init__(self, d_model, d_freq, n_head, max_n_spks, dropout_rate):
        super().__init__()
        
        class AttractorDecoder(nn.Module):
            def __init__(self, d_model, n_head, dropout_rate):
                super().__init__()
                self.net1 = TransDecoderBlock(d_model, 4*d_model, n_head, dropout_rate)
                self.net2 = TransDecoderBlock(d_model, 4*d_model, n_head, dropout_rate)

            def forward(self, q, kv):
                # q: B, K, C
                # kv: B, T, C
                q = self.net1(q, kv) # B, K, C
                q = self.net2(q, kv) # B, K, C

                return q

        class SplitModule(nn.Module):
            def __init__(self, d_model):
                super().__init__()
                self.fusion = nn.Sequential(nn.Linear(2*d_model, 4*d_model),
                                            nn.SiLU(),
                                            nn.Linear(4*d_model, d_model))
                
            def forward(self, x, att):
                # x: B, T, F, C
                # att: B, K, C
                B, T, F, C = x.shape
                K = att.shape[1]
                x = x.unsqueeze(1).expand(-1, K, -1, -1, -1) # B, K, T, F, C
                att = att.unsqueeze(2).unsqueeze(2).expand(-1, -1, T, F, -1) # B, K, T, F, C
                x = torch.cat([x, att], dim=-1) # B, K, T, F, 2C
                x = self.fusion(x) # B, K, T, F, C
                return x
            

        self.layernorm = nn.LayerNorm(d_model)
        self.spk_query = nn.Parameter(torch.randn(1, max_n_spks+2, d_model))
        self.dec = AttractorDecoder(d_model, n_head, dropout_rate)
        self.pres_linear = nn.Linear(d_model, 1)
        self.split = SplitModule(d_model)
        self.max_n_spks = max_n_spks
        self.pe_tf = self.get_2d_sinusoids(5000, 1500, d_model)
                

    def forward(self, x, n_spks=None, prob_thres=0.5):
        # x: B, T, F, C
        # Example usage:
        #   - n_spks=None: estimate speakers from presence probs (inference, B=1)
        #   - n_spks=2: all samples have 2 speakers (training)
        #   - n_spks=torch.tensor([2, 3, 1]): per-sample counts (training)

        kv = self.layernorm(x)
        B, T, F, C = kv.shape
        # Prepare query depending on n_spks
        q = self.spk_query.expand(B, -1, -1) # B, K+1, C

        # add 2d positional encoding and decode for attractor
        # Sinusoids are not learned; extend the table if a clip is longer than
        # the 5000-frame cache (STFT hop 64 @ 8 kHz ≈ 40 s).
        if T > self.pe_tf.shape[0] or F > self.pe_tf.shape[1]:
            self.pe_tf = self.get_2d_sinusoids(
                max(T, int(self.pe_tf.shape[0])),
                max(F, int(self.pe_tf.shape[1])),
                C,
            )
        kv = kv + self.pe_tf[:T, :F, :].unsqueeze(0).to(device=kv.device, dtype=kv.dtype) # B, T, F, C
        kv = kv.reshape(B, -1, C)

        att = self.dec(q, kv) # B, K+1, C
        att = att / (att.norm(dim=-1, keepdim=True) + 1e-8)
        logits = self.pres_linear(att).squeeze(-1) # B, K+1, F
        probs = torch.sigmoid(logits) # B, K+1
        
        x = self.split(x, att) # B, K, C
        # x = self.split(x, att[:,:-1]) # B, K, C
        speaker_mask, x_residual = None, None
        if n_spks is None: # 1. Inference mode: estimate number of speakers based on probability
            assert x.size(0) == 1, "Inference mode (n_spks=None) assumes batch size of 1" # Assuming batch size is 1
            # Count only speaker slots 1..max_n_spks (not residual/extra tokens).
            # Training turns on a prefix of attractors, so take the first n_est.
            n_est = int((probs[0, 1 : 1 + self.max_n_spks] > prob_thres).sum().item())
            n_est = max(n_est, 1)
            x = x[:, 1 : 1 + n_est] # B, estimated_K, T, F, C
        else:
            assert isinstance(n_spks, torch.Tensor), "n_spks must be None or torch.Tensor"  # Training mode with variable speakers per batch
            B, Kp2 = probs.shape
            if B == 1:
                x_residual = torch.cat([x[:,:1], x[:, int(n_spks.item())+1:]], dim=1)
                x = x[:, 1:int(n_spks.item())+1] # B, K, T, F, C
            else:
                K = Kp2 - 2  # Number of speakers (excluding presence token)
                speaker_mask = torch.zeros(B, K, device=x.device, dtype=torch.bool)
                for i, n_spk in enumerate(n_spks):
                    speaker_mask[i, :int(n_spk)] = True

        return x, {"logits":logits, "probs":probs, "split_res":x_residual}, speaker_mask

    def sinusoids(self, length, channels, max_timescale=10000):
        """Returns sinusoids for positional embedding"""
        assert channels % 2 == 0
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)    

    def get_2d_sinusoids(self, T, F, channels, max_timescale=10000):

        channels_per_axis = channels // 2
        t_sinusoid = self.sinusoids(T, channels_per_axis, max_timescale)
        f_sinusoid = self.sinusoids(F, channels_per_axis, max_timescale)
        
        t_sinusoid = t_sinusoid.unsqueeze(1).expand(-1, F, -1) # T, F, C/2
        f_sinusoid = f_sinusoid.unsqueeze(0).expand(T, -1, -1) # T, F, C/2
        
        return torch.cat([t_sinusoid, f_sinusoid], dim=-1) # T, F, C
    

class RecorrFiLM(nn.Module):
    """Identity-init FiLM: inject embedded re-correlation into decoder features.

    Zero-init Linear so gamma=0, beta=0 at construction → output == input.
    pair=True concatenates (z_xx, r_xs) on the channel axis (Wiener pair).
    """

    def __init__(self, d_model, d_corr, kernel_sizes=(3, 3), pair=False):
        super().__init__()
        k0, k1 = kernel_sizes
        in_ch = 2 * d_corr if pair else d_corr
        self.pair = pair
        self.embed = nn.Sequential(
            nn.Conv2d(in_ch, 4 * d_model, kernel_size=k0, padding=k0 // 2),
            nn.SiLU(),
            nn.Conv2d(4 * d_model, d_model, kernel_size=k1, padding=k1 // 2),
        )
        self.norm = nn.RMSNorm(d_model)
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, features, z_flat):
        # features: B, N, T, F, C
        # z_flat:   B, N, T, F, d_corr
        B, N, T, F, C = features.shape
        z = z_flat.reshape(B * N, T, F, -1).permute(0, 3, 1, 2)
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.embed(z).permute(0, 2, 3, 1)
        h = self.norm(h)
        gamma, beta = self.film(h).chunk(2, dim=-1)
        # Bound modulation; tanh(0)=0 so identity-init is preserved.
        gamma = torch.tanh(gamma)
        beta = torch.tanh(beta)
        feat = features.reshape(B * N, T, F, C)
        return (feat * (1.0 + gamma) + beta).reshape(B, N, T, F, C)


class FilterResidualGate(nn.Module):
    """Zero-init complex scalar gate g for w = w_nn + g ⊙ z."""

    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)
        self.act = nn.Tanh()

    def forward(self, x):
        # x: B, N, T, F, C  →  complex g: B, N, T, F
        g = self.act(self.net(x))
        return torch.complex(g[..., 0].contiguous(), g[..., 1].contiguous())


class FilterPairResidualGate(nn.Module):
    """Pair residual: w ← w_nn + g_r ⊙ r_xs + g_x ⊙ z_xx.

    Gates see ``concat(h, r_xs, z_xx)`` so they can mix the Wiener pair, not
    only decoder features. Weights start at 0. ``g_x`` bias stays 0 (mixture
    auto-corr must not leak into a pretrained filter). ``g_r`` bias defaults
    to 0 so identity holds even after ``r_xs`` leaves 0; SI-SNR opens ``g_r``
    only if the residual helps.
    """

    def __init__(self, d_model, d_corr, g_r_bias=0.0):
        super().__init__()
        in_dim = int(d_model) + 2 * int(d_corr)
        self.g_r = nn.Linear(in_dim, 2)
        self.g_x = nn.Linear(in_dim, 2)
        nn.init.zeros_(self.g_r.weight)
        nn.init.zeros_(self.g_r.bias)
        nn.init.zeros_(self.g_x.weight)
        nn.init.zeros_(self.g_x.bias)
        self.g_r.bias.data[0] = float(g_r_bias)
        self.act = nn.Tanh()

    def forward(self, h, r_flat, z_xx_flat):
        r_flat = r_flat.detach()
        z_xx_flat = z_xx_flat.detach()
        x = torch.cat([h, r_flat, z_xx_flat], dim=-1)
        gr = self.act(self.g_r(x))
        gx = self.act(self.g_x(x))
        return (
            torch.complex(gr[..., 0].contiguous(), gr[..., 1].contiguous()),
            torch.complex(gx[..., 0].contiguous(), gx[..., 1].contiguous()),
        )


class PairCondFilterHead(nn.Module):
    """Direct 9-tap filter: the output *is* w, not a residual on WSJ/SR w_nn.

    Same observations as a bin-local linear Wiener — (r_xs, diag(R), packed R)
    — plus decoder h. D and R stay detached. r_xs may stay in-graph. No
    closed-form w as input. Last-layer weight 0 + identity-tap bias → Ŷ=X
    at construction only; no tanh so Wiener-scale taps are representable.
    """

    def __init__(
        self,
        d_model,
        d_corr,
        n_taps,
        r_pack_dim,
        num_mics=1,
        L_time=3,
        L_h=1,
        L_p=1,
        ref_ch=0,
        clamp=8.0,
    ):
        super().__init__()
        in_dim = int(d_model) + int(d_corr) + int(n_taps) + int(r_pack_dim)
        hidden = int(d_model)
        self.clamp = float(clamp)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, int(d_corr))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.identity_re = identity_tap_real_index(
            num_mics, L_time, L_h, L_p, ref_ch=ref_ch
        )
        self.fc2.bias.data[self.identity_re] = 1.0

    def forward(self, h, r_flat, d_flat, r_pack, detach_r=True):
        r_in = r_flat.detach() if detach_r else r_flat
        x = torch.cat(
            [
                h,
                r_in,
                d_flat.detach(),
                r_pack.detach(),
            ],
            dim=-1,
        )
        w = self.fc2(self.act(self.fc1(x)))
        return w.clamp(-self.clamp, self.clamp)


class RxsHead(nn.Module):
    """Predict r_xs as a speaker-wise residual on mixture SCOT z_xx.

    Input is ``concat(h, z_xx)``. Last linear is zero-init so pred=0 at
    construction (identity Recorr). ``2*tanh`` matches ``sanitize_corr``
    clamp [-2, 2].
    """

    def __init__(self, d_model, d_corr, out_scale=2.0):
        super().__init__()
        hidden = int(d_model)
        self.out_scale = float(out_scale)
        self.fc1 = nn.Linear(int(d_model) + int(d_corr), hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, int(d_corr))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.net = self.fc2  # alias for weight logs / older tests

    def forward(self, h, z_xx):
        x = torch.cat([h, z_xx], dim=-1)
        return self.out_scale * torch.tanh(self.fc2(self.act(self.fc1(x))))


class FilterEstimator(nn.Module):
    def __init__(self, d_model, num_mics, taps_freq, taps_frame, MIMO=True):
        super().__init__()

        self.L_p, self.L_f = taps_frame[0], taps_frame[1]
        self.L_h, self.L_l = taps_freq[0], taps_freq[1]
        self.L_time = self.L_p + 1 + self.L_f
        self.L_freq = self.L_h + 1 + self.L_l
        self.out_mics = num_mics if MIMO else 1

        class MaskEstim(nn.Module):
            def __init__(self, d_model, num_mics, out_mics, L_time, L_freq):
                super().__init__()
                self.net = nn.Linear(d_model, 3*num_mics*out_mics*L_time*L_freq)
                self.mag_act = nn.Softplus()
                self.com_act = nn.Tanh()

            def forward(self, x):
                B, N, T, F, C  = x.shape
                x = self.net(x)
                x = x.reshape(B*N, T, F, -1, 3)
                x = self.mag_act(x[...,[0]])*self.com_act(x[...,1:]) # B*N, T, F, C, 2
                x = x.permute(0, 3, 1, 2, 4) # B*N, C, T, F, 2
                return x

        self.mask = MaskEstim(d_model, num_mics, self.out_mics, self.L_time, self.L_freq)
        self.num_mics = num_mics
        self.frame_win_len = taps_frame

        
    def forward(self, x):
        # x : B, T, F, C 
        B, N, T, F, C = x.shape
        
        mask = self.mask(x) # B, N, MMW, T, F, 2
        M = self.num_mics
        M_o = self.out_mics
        L_time = self.L_time
        L_freq = self.L_freq
        mask = mask.reshape(B, N, M_o, M, L_freq*L_time, T, F, 2)
        mask = mask.permute(0, 2, 3, 4, 6, 5, 1, 7) # B, M_o, M, L_freq*L_time, F, T, N, 2
        mask = torch.complex(mask[...,0], mask[...,1])  # B, M_o, M, W, F, T, N
        mask = list(torch.unbind(mask, dim=-1))

        return mask