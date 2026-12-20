# PLAIN-ENGLISH SUMMARY: All 90 weekly group tests with BH correction, the effect-size heatmap, individual trajectories, and the check of the earlier blinded claims.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13 / Phase 7.3-7.4: consolidated weekly group differences, effect-size heatmap, individual trajectories,
and reassessment of the previous blinded-analysis claims with the true labels.

Reuses v1 per-week numbers (04_Statistical_Analysis/S3_between_group_per_week.csv: Δ means/SD, exact permutation p,
Holm across 6 weeks within feature, Hedges g with BC-bootstrap CI) and adds BH across all feature×week tests.
Multivariate numbers for 7.4 are read from v1 S4_multivariate_permutation.csv; complete-separation counts are new.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import (STAT1, STAT2, MICE, ISC, LAB, OBS, BLIND, C_CTRL, C_EX, GREY, WINE, WKL,  # noqa: E402
                            load_mw, mw_vec, bh, hedges_g, savefig, md_table, fmt_p)

mw = load_mw()
pw = pd.read_csv(STAT1 / 'S3_between_group_per_week.csv')
bb = pd.read_csv(STAT1 / 'S3_baseline_balance.csv')

FEATS = ['HR', 'RR', 'log_HRV', 'log_rMSSD', 'pNN50', 'PR', 'PQ', 'QRS', 'QT', 'QTc',
         'PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'R_amplitude_weeknorm']
LABEL = {'HR': 'HR (bpm)', 'RR': 'RR (ms)', 'log_HRV': 'log HRV', 'log_rMSSD': 'log rMSSD', 'pNN50': 'pNN6 (%)',
         'PR': 'PR raw (ms)', 'PQ': 'PQ raw (ms)', 'QRS': 'QRS raw (ms)', 'QT': 'QT raw (ms)',
         'QTc': 'QTc Mitchell (ms)', 'PR_RRcorr': 'PR RR-corr (ms)', 'PQ_RRcorr': 'PQ RR-corr (ms)',
         'QRS_RRcorr': 'QRS RR-corr (ms)', 'QT_RRcorr': 'QT RR-corr (ms)', 'R_amplitude_weeknorm': 'R amp wk-norm (ratio)'}

# ------------------------------------------------------------------ 7.3 consolidated table
t = pw[pw.feature.isin(FEATS)].copy()
t['feature'] = pd.Categorical(t.feature, FEATS, ordered=True)
t = t.sort_values(['feature', 'week']).reset_index(drop=True)
# sanity: recompute g and Δ means from mouse_week_long for every row
for i, r in t.iterrows():
    D = mw_vec(mw, int(r.week), f'{r.feature}_delta')
    assert np.isclose(D[ISC].mean(), r.mean_C) and np.isclose(D[~ISC].mean(), r.mean_H)
    assert np.isclose(hedges_g(D[ISC], D[~ISC]), r.hedges_g)
t['BH_all_feature_weeks'] = bh(t.perm_p.values)
out = pd.DataFrame({
    'feature': t.feature.astype(str), 'week': t.week.map(lambda w: f'W{w}'),
    'delta_mean_Control': t.mean_C, 'delta_SD_Control': t.SD_C,
    'delta_mean_Exercise': t.mean_H, 'delta_SD_Exercise': t.SD_H,
    'diff_Ex_minus_C': t.diff_H_minus_C, 'hedges_g': t.hedges_g, 'g_BC_lo': t.g_boot_lo, 'g_BC_hi': t.g_boot_hi,
    'exact_perm_p': t.perm_p, 'holm_within_feature_6wk': t.perm_p_holm, 'BH_all_90_tests': t.BH_all_feature_weeks,
    'MW_exact_p': t.MW_p})
out.to_csv(STAT2 / 'S13_weekly_group_differences.csv', index=False)
n_tests = len(out)
n_nom = int((out.exact_perm_p < 0.05).sum())
n_holm = int((out.holm_within_feature_6wk < 0.05).sum())
n_bh = int((out.BH_all_90_tests < 0.05).sum())
print(f'{n_tests} tests; nominal p<0.05: {n_nom}; Holm<0.05: {n_holm}; BH<0.05: {n_bh}; min BH {out.BH_all_90_tests.min():.3f}')
sig = out[out.exact_perm_p < 0.05].copy()
sigmd = pd.DataFrame({'Feature': sig.feature.map(LABEL), 'Week': sig.week,
                      'Δ Control': sig.delta_mean_Control.map('{:.2f}'.format),
                      'Δ Exercise': sig.delta_mean_Exercise.map('{:.2f}'.format),
                      'Diff (Ex−C)': sig.diff_Ex_minus_C.map('{:.2f}'.format),
                      'g [BC 95% CI]': [f'{g:.2f} [{lo:.2f}, {hi:.2f}]' for g, lo, hi in zip(sig.hedges_g, sig.g_BC_lo, sig.g_BC_hi)],
                      'exact p': sig.exact_perm_p.map(fmt_p), 'Holm (6 wk)': sig.holm_within_feature_6wk.map(fmt_p),
                      'BH (90)': sig.BH_all_90_tests.map(fmt_p)})
(STAT2 / 'S13_weekly_group_differences_significant.md').write_text(md_table(sigmd))
G = out.pivot(index='feature', columns='week', values='hedges_g').loc[FEATS]
P = out.pivot(index='feature', columns='week', values='exact_perm_p').loc[FEATS]
gmd = pd.DataFrame({'Feature': [LABEL[f] for f in FEATS]})
for w in [f'W{i}' for i in range(1, 7)]:
    gmd[w] = [f'{G.loc[f, w]:.2f} ({P.loc[f, w]:.3f})' for f in FEATS]
(STAT2 / 'S13_weekly_g_p_grid.md').write_text(md_table(gmd))
print(sigmd.to_string())

# ------------------------------------------------------------------ heatmap (Base = baseline balance, absolute)
base_g = bb.set_index('feature').reindex(FEATS)
M = np.column_stack([base_g.hedges_g.values, G.values])
Hm = out.pivot(index='feature', columns='week', values='holm_within_feature_6wk').loc[FEATS].values
fig, ax = plt.subplots(figsize=(9.6, 8.4))
lim = np.nanmax(np.abs(M))
im = ax.imshow(M, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if not np.isfinite(v):
            ax.text(j, i, '–', ha='center', va='center', fontsize=9, color=GREY)
            continue
        if j == 0:
            mark = '' if base_g.perm_p.values[i] >= 0.05 else '°'
        else:
            p, ph = P.values[i, j - 1], Hm[i, j - 1]
            mark = '**' if ph < 0.05 else ('*' if p < 0.05 else '')
        ax.text(j, i, f'{v:.2f}{mark}', ha='center', va='center', fontsize=9,
                color='white' if abs(v) > 0.6 * lim else 'black')
ax.axvline(0.5, color='k', lw=1.5)
ax.set_xticks(range(7)); ax.set_xticklabels(['Base\n(absolute)'] + [f'W{i}\n(Δ)' for i in range(1, 7)])
ax.set_yticks(range(len(FEATS))); ax.set_yticklabels([LABEL[f] for f in FEATS])
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label('Hedges g (Exercise-trained − Control)')
ax.set_title('Weekly group differences in ECG change from baseline\n'
             '* exact permutation p < 0.05 (unadjusted); ** also Holm < 0.05 across 6 weeks', fontsize=12)
fig.text(0.01, 0.005, f'n = 4 Control vs 6 Exercise-trained mice. {n_nom}/{n_tests} weekly tests p < 0.05 '
         f'(≈{0.05 * n_tests:.1f} expected by chance); BH across all {n_tests}: {n_bh} survive. '
         'Base column = baseline balance (absolute medians; none p < 0.05).', fontsize=8.5, color=GREY)
fig.tight_layout(rect=(0, 0.02, 1, 1))
savefig(fig, 'S13_effect_size_heatmap')

# ------------------------------------------------------------------ individual trajectories (Δ, all mice)
TRJ = ['HR', 'RR', 'log_HRV', 'log_rMSSD', 'pNN50', 'QTc', 'PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr',
       'QT', 'R_amplitude_weeknorm']
fig, axes = plt.subplots(3, 4, figsize=(17, 11.5), sharex=True)
x = np.arange(7)
for ax, f in zip(axes.ravel(), TRJ):
    Y = np.column_stack([np.zeros(10)] + [mw_vec(mw, w, f'{f}_delta') for w in range(1, 7)])
    for m in MICE:
        col = C_CTRL if ISC[m] else C_EX
        ax.plot(x, Y[m], color=col, alpha=0.35, lw=1)
        ax.text(6.12, Y[m, 6], str(m), fontsize=7.5, color=col, va='center')
    for isc, col, nm in [(True, C_CTRL, 'Control (sedentary), n = 4'), (False, C_EX, 'Exercise-trained, n = 6')]:
        mu = Y[ISC == isc].mean(0); se = Y[ISC == isc].std(0, ddof=1) / np.sqrt((ISC == isc).sum())
        ax.plot(x, mu, color=col, lw=2.6, label=nm); ax.fill_between(x, mu - se, mu + se, color=col, alpha=0.18, lw=0)
    for j, w in enumerate(range(1, 7)):
        p = P.loc[f, f'W{w}'] if f in P.index else np.nan
        if p < 0.05:
            ax.text(w, ax.get_ylim()[1], '*', ha='center', va='top', fontsize=14, color=WINE)
    ax.axhline(0, color=GREY, lw=0.8, ls=':')
    ax.set_title(LABEL[f], fontsize=11); ax.set_ylabel('Δ from own baseline')
    ax.set_xticks(x); ax.set_xticklabels(WKL); ax.set_xlim(-0.2, 6.5)
axes[0, 0].legend(fontsize=8.5, frameon=False, loc='upper left')
fig.suptitle('Individual change-from-baseline trajectories (thin = mouse, label = mouse code; thick = group mean ± SEM; '
             '* exact p < 0.05 unadjusted)', fontsize=12.5)
fig.tight_layout()
savefig(fig, 'S13_individual_trajectories')

# ------------------------------------------------------------------ 7.4 blinded claims
mv = pd.read_csv(STAT1 / 'S4_multivariate_permutation.csv')
m16 = mv[(mv.feature_set == 'all 16 main features') & (mv.scope == 'single week')].set_index('week')
MAIN16 = ['HR', 'RR', 'log_HRV', 'CV', 'log_rMSSD', 'pNN50', 'PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'QTc',
          'ST_RRcorr', 'QT_dispersion', 'QTc_dispersion', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']


def complete_sep(y, ctrl_mask):
    c, h = y[ctrl_mask], y[~ctrl_mask]
    return bool(c.max() < h.min() or h.max() < c.min())


blind_mask = LAB[BLIND]
true_mask = LAB[OBS]
assert (true_mask == ISC).all()
sep_rows = []
for w in range(1, 7):
    for kind, suf in [('Δ', '_delta'), ('absolute', '_median')]:
        nt = sum(complete_sep(mw_vec(mw, w, f + suf), true_mask) for f in MAIN16)
        nb = sum(complete_sep(mw_vec(mw, w, f + suf), blind_mask) for f in MAIN16)
        feats_t = [f for f in MAIN16 if complete_sep(mw_vec(mw, w, f + suf), true_mask)]
        sep_rows.append(dict(week=f'W{w}', measure=kind, n_features_complete_sep_true=nt,
                             n_features_complete_sep_blinded=nb, features_true=', '.join(feats_t)))
sep = pd.DataFrame(sep_rows)
sep.to_csv(STAT2 / 'S13_complete_separation_counts.csv', index=False)
print(sep.to_string())
uni = out.copy()
w2 = uni[(uni.week == 'W2') & (uni.exact_perm_p < 0.05)]
pw16 = pw[pw.feature.isin(MAIN16)]
n_w2 = int((pw16[pw16.week == 2].perm_p < 0.05).sum())
n_w4 = int((pw16[pw16.week == 4].perm_p < 0.05).sum())
s6 = sep[(sep.week == 'W6')].set_index('measure')
claims = pd.DataFrame([
    dict(claim='Blinded control set = {3, 4, 6, 8}',
         true_label_result='True controls = {3, 4, 7, 8} (Stage-1 verified). 3/4 overlap; mice 6 (Exercise-trained) and 7 (Control) swapped.',
         verdict='Incorrect allocation (2 of 10 mice mislabelled)'),
    dict(claim='Group divergence from W2',
         true_label_result=(f'W2: {n_w2}/16 main features p < 0.05 (R amp wk-norm only, p = '
                            f'{pw[(pw.feature == "R_amplitude_weeknorm") & (pw.week == 2)].perm_p.iloc[0]:.3f}, Holm '
                            f'{pw[(pw.feature == "R_amplitude_weeknorm") & (pw.week == 2)].perm_p_holm.iloc[0]:.3f}; '
                            'baseline imbalance g = 1.10). PERMANOVA (16 features) W2 p = '
                            f'{m16.loc[2, "p_permanova"]:.3f} (blinded labels {m16.loc[2, "p_permanova_blinded_labels"]:.3f}). '
                            'First credible univariate divergence W5.'),
         verdict='Not reproduced'),
    dict(claim='Multivariate pattern from W4',
         true_label_result=(f'PERMANOVA W4 p = {m16.loc[4, "p_permanova"]:.3f} (rank {int(m16.loc[4, "rank_true_labelling_permanova"])}/210); '
                            f'blinded labels p = {m16.loc[4, "p_permanova_blinded_labels"]:.3f}. {n_w4}/16 features p < 0.05 at W4. '
                            f'Only W5 separates (p = {m16.loc[5, "p_permanova"]:.3f}; Holm 6 wk {m16.loc[5, "p_permanova_holm_6wk"]:.3f}).'),
         verdict='Not reproduced (multivariate separation only at W5, not multiplicity-robust)'),
    dict(claim='Complete separation at W6',
         true_label_result=(f'PERMANOVA W6 p = {m16.loc[6, "p_permanova"]:.3f} (blinded {m16.loc[6, "p_permanova_blinded_labels"]:.3f}). '
                            f'Features with complete separation at W6, true labels: Δ {s6.loc["Δ", "n_features_complete_sep_true"]}/16, '
                            f'absolute {s6.loc["absolute", "n_features_complete_sep_true"]}/16 '
                            f'({s6.loc["absolute", "features_true"] or "none"}); blinded labels: Δ '
                            f'{s6.loc["Δ", "n_features_complete_sep_blinded"]}/16, absolute {s6.loc["absolute", "n_features_complete_sep_blinded"]}/16. '
                            'Primary LOMO classifier W6 BA 0.58 (p = 0.333).'),
         verdict=('Partly: absolute W6 levels of 4/16 single variability/dispersion features separate completely '
                  '(chance per feature 2/210); not in change from baseline (0/16) and not multivariately; '
                  'held-out classification fails')),
    dict(claim='Blinded labelling separates the data strongly',
         true_label_result=(f'Blinded labelling is the single most separable of the 210 labellings at W5 and W6 '
                            f'(PERMANOVA p = {m16.loc[5, "p_permanova_blinded_labels"]:.3f} / {m16.loc[6, "p_permanova_blinded_labels"]:.3f}).'),
         verdict='Circular: the labelling was derived from the data, so its p-values are not valid inference'),
])
claims.to_csv(STAT2 / 'S13_blinded_claims_reassessed.csv', index=False)
(STAT2 / 'S13_blinded_claims_reassessed.md').write_text(md_table(claims))
print(claims.to_string())
