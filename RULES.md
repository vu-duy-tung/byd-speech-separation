# RecorrNet rules

Read this file **before** changing Recorr architecture, losses, or the fine-tune recipe. If a proposed fix fights a rule, drop the fix.

## Directly predict the deep filter

The applied 9-tap filter **is** Recorr’s filter-head output. It is not a residual on anything else.

- **Do not** set \(w \leftarrow w_{\mathrm{nn}}+\Delta w\) where \(w_{\mathrm{nn}}\) is SR-CorrNet’s `FilterEstimator` (including the WSJ-init copy). Recorr must win as its own map from \((R,r,h)\), not as a patch on WSJ/SR.
- **Do not** keep a permanent mixture-tap residual \(w \leftarrow w_{\mathrm{id}}+\Delta w\) with a bounded \(\Delta w\) (e.g. \(2\tanh\)). That cannot implement a Wiener-scale filter.
- Identity \(\hat Y=X\) is **initialization only**: last-layer weight \(0\), bias \(=\) current-bin tap. After step 1 the head is free to emit any 9-tap \(w\).
- `FilterEstimator` may stay in the graph at \(\times 0\) for DDP. It must not define the applied \(w\).

## Avoid data leakage

Eval and real-world inference have no clean \(S\). Train and infer must use the same filter inputs.

- Never feed oracle \(S\), oracle \(\bar r^*\), or teacher-forced \(r^*\) into \(\Delta w\) / \(w\).
- \(L_{rxs}\) vs \(\bar r^*=\mathrm{smooth}(\tilde x^*S)/s\) is a **loss**, not an input.
- Never feed closed-form \(w_{\mathrm{lin}}=(R+\lambda I)^{-1}r\) (or diagonal Wiener) as a head input. That lets the net copy the linear teacher instead of beating it.
- Plugin \(r(\hat Y)\) is allowed only from **Recorr’s own final-filter first pass** \(\hat Y_0\). Not decoder-layer FiLM, not SepRe `filter_estim_aux` \(\hat Y\), not WSJ/SR \(w_{\mathrm{nn}}\).
- `detach_rxs_head`: \(L_{rxs}\) / SI-SNR through \(\hat r\) must not enter the backbone via the \(r_{xs}\) MLP (invert-to-\(S\)). The backbone may still train through \(h\) in the filter head.

## Do not use mixture consistency

\(\sum_k \hat Y_k = X\) is **not** true. There is background noise (this recipe includes `mix_both`), and real-world inference is worse. Do not add \(\|\sum_k\hat Y_k-X\|^2\) or any “the estimates must reconstruct the mixture” loss.

Do **not** use CER / an ASR model as a training loss.

Presence BCE (empty vs occupied slots) is allowed. It does not assume the mixture is a sum of sources.

## Wiener inspiration (what we actually measured)

`scripts/recorr/probe_linear_filter_from_stats.py` (oracle \(S\), \(K=12\), same 3×3 neighborhood):

| linear filter from \((S,X)\) | 2mix SI-SNR |
| --- | ---: |
| full Wiener \(w=(R+\lambda I)^{-1}r\) | **12.19** |
| diagonal Wiener \(r_i/(D_i+\lambda)\) | 6.45 |
| matched \(w=r_{xs}\) | −0.88 |
| anything from only \((r_{xs},\ R\) center column\()\) | −7 to −28 |

So a **trustworthy linear teacher** needs **full** time-varying \(R_{xx}\) (packed Hermitian, not the center column) **and** \(r_{xs}\). Recorr’s goal is a **deep** 9-tap filter on those same observations plus decoder \(h\), strictly better than that linear map — not a copy of it, and not a residual on WSJ’s filter.

## Other constraints that still hold

- Fair FT: English `1ch_WSJ_var_2_5spk` init, Aishell recipe `1ch_aishell1mix_var_2_5spk_clean_both`. Restart from WSJ after a wiring change; do not continue a leaked / residual-on-\(w_{\mathrm{nn}}\) run.
- No freeze-backbone. No “wait \(N\) epochs then inject.”
- Plugin \(r\) only at the **final** 9-tap filter, not into decoder layers.
- Pass-1 PIT SI-SNR is OK when pass-2 \(r(\hat Y_0)\) is detached, so \(\hat r\) still sees SI-SNR.
