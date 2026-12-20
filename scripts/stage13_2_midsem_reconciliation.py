# PLAIN-ENGLISH SUMMARY: Explains why the mid-semester Week-6 bar charts differ from the mouse-level analysis (QC, rate, multiplicity).
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13 / Phase 7.2: reconcile the mid-semester Week-6 ECG bar charts with the v2 mouse-level analysis.

Mid-sem deck (00_New_Source_Inputs/Mtp_present*.pdf, pp. 7-9): W6 only, bars = mean ± SEM of
per-mouse MEANS, Welch t, no multiplicity correction. Star levels and approximate group means were read by eye
from the rendered pages (pdftoppm, 200 dpi); reading error ≈ ±2 % of each axis span.

Analyses per feature (n = 4 Control vs 6 Exercise-trained, mouse = unit):
  M1  deck replication: Welch t on per-mouse means of ALL W6 segments (03_Cleaned_Data/recordings_all.csv,
      i.e. including the 10 W6 segments excluded by the Stage-2 QC rules HR < 300 bpm / QRS > 20 ms)
  M2  Welch t on per-mouse means of QC-retained W6 segments (recordings_clean.csv)
  M3  v2: exact permutation (210 relabellings) on per-mouse W6 MEDIANS (QC-retained), Hedges g [BC bootstrap CI],
      Holm and BH across the 16-feature family
  M4  v2: change from baseline (W6 median − Base median), exact permutation, Hedges g, Holm across 16
  M5  v2: RR-corrected intervals (within-mouse baseline regression, Stage 2): Δ at W6, exact permutation
Outputs: 04_Statistical_Analysis/v2/S13_midsem_reconciliation.csv/.md, S13_midsem_means_comparison.csv,
         figures S13_midsem_reconciliation, S13_midsem_pvalue_comparison
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import (DATA, STAT2, MICE, ISC, SEED, C_CTRL, C_EX, GREY, WINE, load_mw, mw_vec,  # noqa: E402
                            exact_perm_p, hedges_g, boot_g_bc, welch, holm, bh, stars, savefig, md_table, fmt_p)

rng = np.random.default_rng(SEED)
mw = load_mw()
rall = pd.read_csv(DATA / 'recordings_all.csv')
rcl = pd.read_csv(DATA / 'recordings_clean.csv')

# feature: (label, unit, deck stars, deck Control mean read, deck Exercise mean read, Δ variable, RR-corr variable)
F = {
    'HR': ('HR', 'bpm', '***', 740, 535, 'HR', None),
    'RR': ('RR interval', 'ms', '***', 83.5, 131, 'RR', None),
    'HRV': ('HRV', 'bpm', '*', 33, 58, 'log_HRV', None),
    'rMSSD': ('rMSSD', 'ms', '**', 5, 25, 'log_rMSSD', None),
    'pNN50': ('pNN50 (>6 ms)', '%', '**', 15, 56, 'pNN50', None),
    'CV': ('CV of RR', '%', '**', 4.9, 12.2, 'CV', None),
    'PR': ('PR interval', 'ms', '**', 27, 36.5, 'PR', 'PR_RRcorr'),
    'PQ': ('PQ interval', 'ms', '**', 20.7, 28.2, 'PQ', 'PQ_RRcorr'),
    'QRS': ('QRS duration', 'ms', '**', 9.3, 12.5, 'QRS', 'QRS_RRcorr'),
    'QT': ('QT interval', 'ms', '***', 41.5, 64, 'QT', 'QT_RRcorr'),
    'QTc': ('QTc (Mitchell)', 'ms', '***', 45.5, 55.5, 'QTc', 'QT_RRcorr'),
    'ST': ('ST interval', 'ms', '***', 32.5, 52, 'ST', 'ST_RRcorr'),
    'QT_dispersion': ('QT dispersion', 'ms', '**', 29.5, 56, 'QT_dispersion', None),
    'QTc_dispersion': ('QTc dispersion', 'ms', '**', 30.5, 48.3, 'QTc_dispersion', None),
    'R_amplitude': ('R amplitude', 'mV', 'ns', 0.64, 0.66, 'R_amplitude_weeknorm', None),
    'SR_amplitude': ('S-R amplitude', 'mV', 'ns', 0.88, 0.84, 'SR_amplitude_weeknorm', None),
}
FEATS = list(F)
INTERVALS = ['PR', 'PQ', 'QRS', 'QT', 'QTc', 'ST']


def per_mouse(df, k, how):
    d = df[df.week == 6].groupby('mouse')[k].agg(how)
    return d.loc[MICE].values.astype(float)


w6_all = rall[rall.week == 6]
excl = w6_all[w6_all.exclude]
n_excl_by_mouse = excl.groupby('mouse').size().to_dict()

rows, means_rows, pm = [], [], {}
for k in FEATS:
    lab, unit, dstar, dC, dH, dvar, rrvar = F[k]
    a_mean = per_mouse(rall, k, 'mean')         # deck replication (no QC)
    c_mean = per_mouse(rcl, k, 'mean')          # QC-retained means
    a_med = per_mouse(rall, k, 'median')        # median incl. artefacts (robustness check)
    c_med = mw_vec(mw, 6, f'{k}_median')        # v2 primary summary
    assert np.allclose(c_med, per_mouse(rcl, k, 'median'))
    pm[k] = dict(all_mean=a_mean, clean_mean=c_mean, clean_median=c_med)
    t1, p1 = welch(a_mean[ISC], a_mean[~ISC])
    t2, p2 = welch(c_mean[ISC], c_mean[~ISC])
    t2m, p2m = welch(a_med[ISC], a_med[~ISC])
    p3 = exact_perm_p(c_med)
    g3 = hedges_g(c_med[ISC], c_med[~ISC]); g3lo, g3hi = boot_g_bc(c_med[ISC], c_med[~ISC], rng)
    mwu_p = stats.mannwhitneyu(c_med[~ISC], c_med[ISC], alternative='two-sided', method='exact').pvalue
    D = mw_vec(mw, 6, f'{dvar}_delta')
    p4 = exact_perm_p(D)
    g4 = hedges_g(D[ISC], D[~ISC]); g4lo, g4hi = boot_g_bc(D[ISC], D[~ISC], rng)
    if rrvar:
        R = mw_vec(mw, 6, f'{rrvar}_delta')
        p5 = exact_perm_p(R); g5 = hedges_g(R[ISC], R[~ISC])
        R6 = mw_vec(mw, 6, f'{rrvar}_median')
        p5x = exact_perm_p(R6); g5x = hedges_g(R6[ISC], R6[~ISC])
    else:
        p5 = g5 = p5x = g5x = np.nan
    rows.append(dict(feature=k, label=lab, unit=unit, midsem_stars=dstar,
                     M1_welch_allsegs_t=t1, M1_welch_allsegs_p=p1, M1_stars=stars(p1),
                     M2_welch_QC_t=t2, M2_welch_QC_p=p2, M2_stars=stars(p2),
                     M2b_welch_median_allsegs_p=p2m,
                     M3_perm_median_p=p3, M3_g=g3, M3_g_lo=g3lo, M3_g_hi=g3hi, M3_MWU_exact_p=mwu_p,
                     M4_delta_variable=dvar, M4_delta_perm_p=p4, M4_g=g4, M4_g_lo=g4lo, M4_g_hi=g4hi,
                     M5_RRcorr_variable=rrvar or '', M5_RRcorr_delta_perm_p=p5, M5_RRcorr_delta_g=g5,
                     M5_RRcorr_W6abs_perm_p=p5x, M5_RRcorr_W6abs_g=g5x))
    means_rows.append(dict(feature=k, unit=unit, midsem_read_C=dC, midsem_read_Ex=dH,
                           allsegs_mean_C=a_mean[ISC].mean(), allsegs_mean_Ex=a_mean[~ISC].mean(),
                           QC_mean_C=c_mean[ISC].mean(), QC_mean_Ex=c_mean[~ISC].mean(),
                           QC_median_C=c_med[ISC].mean(), QC_median_Ex=c_med[~ISC].mean(),
                           allsegs_SEM_C=a_mean[ISC].std(ddof=1) / 2, allsegs_SEM_Ex=a_mean[~ISC].std(ddof=1) / np.sqrt(6),
                           allsegs_SD_C=a_mean[ISC].std(ddof=1), allsegs_SD_Ex=a_mean[~ISC].std(ddof=1)))

df = pd.DataFrame(rows)
df['M3_holm16'] = holm(df.M3_perm_median_p.values)
df['M3_BH16'] = bh(df.M3_perm_median_p.values)
df['M4_holm16'] = holm(df.M4_delta_perm_p.values)
df['M4_BH16'] = bh(df.M4_delta_perm_p.values)
df['M2_welch_QC_holm16'] = holm(df.M2_welch_QC_p.values)
df['M1_welch_allsegs_holm16'] = holm(df.M1_welch_allsegs_p.values)
HOLM_FLOOR = 16 / 210


def verdict(r):
    claimed = r.midsem_stars != 'ns'
    why = []
    if not claimed:
        ok = r.M2_welch_QC_p >= 0.05 and r.M3_perm_median_p >= 0.05
        return ('Consistent: no difference (ns in every analysis)' if ok else 'Differs from mid-sem'), ''
    if r.M2_welch_QC_p >= 0.05:
        why.append('Welch significance disappears once the 10 QC-failed W6 segments (mice 0, 5, 6) are removed')
    if r.M3_perm_median_p >= 0.05:
        why.append('exact permutation on per-mouse medians n.s.')
    if r.feature in INTERVALS and np.isfinite(r.M5_RRcorr_delta_perm_p) and r.M5_RRcorr_delta_perm_p >= 0.05:
        why.append('no difference after RR correction (rate-dependent)')
    if r.M4_delta_perm_p >= 0.05:
        why.append('n.s. as change from own baseline')
    if r.M3_holm16 >= 0.05:
        why.append('does not survive Holm across 16 features')
    if r.M2_welch_QC_p >= 0.05 or r.M3_perm_median_p >= 0.05:
        v = 'Not reproduced'
    elif r.feature in INTERVALS and r.M5_RRcorr_delta_perm_p >= 0.05:
        v = 'Rate artefact: nominal W6 difference explained by RR'
    elif r.M4_delta_perm_p >= 0.05:
        v = 'Nominal cross-sectional W6 difference only (not a change from baseline)'
    else:
        v = 'W6 difference, also as change from baseline'
    if r.M3_perm_median_p < 0.05:
        v += '; W6 level survives BH(16), not Holm(16)' if r.M3_BH16 < 0.05 else '; W6 level fails BH and Holm (16)'
    return v, '; '.join(why)


vv = df.apply(verdict, axis=1, result_type='expand')
df['verdict'], df['reasons'] = vv[0], vv[1]
df.to_csv(STAT2 / 'S13_midsem_reconciliation.csv', index=False)
means = pd.DataFrame(means_rows)
means.to_csv(STAT2 / 'S13_midsem_means_comparison.csv', index=False)

# compact markdown table
md = pd.DataFrame({
    'Feature': df.label,
    'Mid-sem claim': df.midsem_stars,
    'Welch, means, all W6 segs (deck replication)': [f'{fmt_p(p)} {s}' for p, s in zip(df.M1_welch_allsegs_p, df.M1_stars)],
    'Welch, means, QC-retained': [f'{fmt_p(p)} {s}' for p, s in zip(df.M2_welch_QC_p, df.M2_stars)],
    'Exact perm, medians: p; g [BC CI]': [f'{fmt_p(p)}; {g:.2f} [{lo:.2f}, {hi:.2f}]' for p, g, lo, hi in
                                          zip(df.M3_perm_median_p, df.M3_g, df.M3_g_lo, df.M3_g_hi)],
    'Holm (16)': [fmt_p(p) for p in df.M3_holm16],
    'Δ-from-baseline: p; g': [f'{fmt_p(p)}; {g:.2f} ({v})' for p, g, v in zip(df.M4_delta_perm_p, df.M4_g, df.M4_delta_variable)],
    'RR-corrected Δ: p; g': [f'{fmt_p(p)}; {g:.2f}' if np.isfinite(p) else 'n/a' for p, g in
                             zip(df.M5_RRcorr_delta_perm_p, df.M5_RRcorr_delta_g)],
    'Verdict': df.verdict})
(STAT2 / 'S13_midsem_reconciliation.md').write_text(md_table(md))
mm = means.copy()
for c in mm.columns[2:]:
    mm[c] = mm[c].map(lambda v: f'{v:.3g}')
(STAT2 / 'S13_midsem_means_comparison.md').write_text(md_table(mm[['feature', 'unit', 'midsem_read_C', 'allsegs_mean_C',
                                                                    'QC_mean_C', 'midsem_read_Ex', 'allsegs_mean_Ex',
                                                                    'QC_mean_Ex', 'QC_median_Ex']]))
print(md.to_string())
print(means.round(2).to_string())
print('excluded W6 segments per mouse:', n_excl_by_mouse, 'Holm floor', HOLM_FLOOR)

# QT-vs-RR rate dependence across mice at W6 (QC-retained medians)
rho_qt_rr = stats.spearmanr(pm['QT']['clean_median'], pm['RR']['clean_median'])
rho_pr_rr = stats.spearmanr(pm['PR']['clean_median'], pm['RR']['clean_median'])
rho_qrs_rr = stats.spearmanr(pm['QRS']['clean_median'], pm['RR']['clean_median'])
extra = pd.DataFrame([dict(pair='QT vs RR (W6 medians, 10 mice)', rho=rho_qt_rr.statistic, p=rho_qt_rr.pvalue),
                      dict(pair='PR vs RR', rho=rho_pr_rr.statistic, p=rho_pr_rr.pvalue),
                      dict(pair='QRS vs RR', rho=rho_qrs_rr.statistic, p=rho_qrs_rr.pvalue),
                      dict(pair='n W6 segments excluded by QC (mouse:n)', rho=np.nan, p=np.nan,
                           note=str(n_excl_by_mouse))])
extra.to_csv(STAT2 / 'S13_midsem_rate_dependence.csv', index=False)
print(extra)

# ------------------------------------------------------------------ figure 1: per-mouse points, deck vs QC
show = ['HR', 'RR', 'QRS', 'QT', 'rMSSD', 'PR']
fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
axs = axes.ravel()
for ax, k in zip(axs[:6], show):
    lab, unit = F[k][0], F[k][1]
    a, c = pm[k]['all_mean'], pm[k]['clean_mean']
    for gi, (isc, col) in enumerate([(True, C_CTRL), (False, C_EX)]):
        idx = [m for m in MICE if ISC[m] == isc]
        x0 = gi * 1.0
        for j, m in enumerate(idx):
            xo = x0 + (j - (len(idx) - 1) / 2) * 0.07
            changed = abs(a[m] - c[m]) > 1e-9
            ax.scatter(xo - 0.13, a[m], s=38, facecolor='white', edgecolor=col, lw=1.5, zorder=3)
            ax.scatter(xo + 0.13, c[m], s=38, color=col, zorder=3)
            if changed:
                ax.annotate('', xy=(xo + 0.13, c[m]), xytext=(xo - 0.13, a[m]),
                            arrowprops=dict(arrowstyle='->', color=WINE, lw=1.1))
                ax.text(xo - 0.2, a[m], str(m), ha='right', va='center', fontsize=8, color=WINE)
        ax.hlines(a[idx].mean(), x0 - 0.3, x0 - 0.0, color=col, lw=2.2, ls=':')
        ax.hlines(c[idx].mean(), x0 + 0.0, x0 + 0.3, color=col, lw=2.2)
    r = df.set_index('feature').loc[k]
    pf = lambda p: ('p<0.001' if p < 0.001 else f'p={p:.3f}')
    ax.set_title(f'{lab}\nmid-sem {r.midsem_stars} | all segs {pf(r.M1_welch_allsegs_p)} | '
                 f'QC {pf(r.M2_welch_QC_p)}', fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Control\n(sedentary)', 'Exercise-\ntrained'], fontsize=9.5)
    ax.set_ylabel(f'{lab} ({unit})'); ax.set_xlim(-0.5, 1.5)
# QT vs RR panel
ax = axs[6]
for isc, col, nm in [(True, C_CTRL, 'Control (sedentary)'), (False, C_EX, 'Exercise-trained')]:
    idx = [m for m in MICE if ISC[m] == isc]
    ax.scatter(pm['RR']['clean_median'][idx], pm['QT']['clean_median'][idx], color=col, s=40, label=nm, zorder=3)
    for m in idx:
        ax.text(pm['RR']['clean_median'][m] + 1, pm['QT']['clean_median'][m], str(m), fontsize=8, color=GREY)
ax.set_xlabel('W6 RR, per-mouse median (ms)'); ax.set_ylabel('W6 QT, per-mouse median (ms)')
ax.set_title(f'QT tracks RR across mice\nSpearman ρ = {rho_qt_rr.statistic:.2f}', fontsize=9.5)
ax.legend(fontsize=8, frameon=False, loc='upper left')
ax = axs[7]; ax.axis('off')
ax.text(0.0, 0.98,
        'Open circle = per-mouse mean of ALL W6 segments\n(reproduces the mid-sem bars);\n'
        'filled = mean after Stage-2 QC.\n'
        'Dotted bar = group mean (all segs);\nsolid bar = group mean (QC).\n\n'
        f'QC removed 10 W6 segments (HR < 300 bpm\nand/or QRS > 20 ms, delineation failures):\n'
        f'mouse 0: {n_excl_by_mouse.get(0, 0)}, mouse 5: {n_excl_by_mouse.get(5, 0)}, mouse 6: {n_excl_by_mouse.get(6, 0)}\n'
        '(all Exercise-trained).\nArrows (wine) mark mice whose mean moved.',
        va='top', fontsize=9.5, color='#222222')
fig.suptitle('Mid-semester Week-6 bars vs QC-retained data (mouse = unit; Welch t on per-mouse means)', fontsize=13)
fig.tight_layout()
savefig(fig, 'S13_midsem_reconciliation')

# ------------------------------------------------------------------ figure 2: p-value ladder
fig, ax = plt.subplots(figsize=(11, 8.2))
order = df.feature.tolist()[::-1]
y = np.arange(len(order))
d = df.set_index('feature').loc[order]
series = [('M1_welch_allsegs_p', 'Welch, means, all W6 segments (deck replication)', WINE, 'o'),
          ('M2_welch_QC_p', 'Welch, means, QC-retained', GREY, 's'),
          ('M3_perm_median_p', 'Exact permutation, medians (v2)', C_EX, 'D'),
          ('M3_holm16', 'Exact permutation, Holm across 16', '#1F3A5F', 'v'),
          ('M4_delta_perm_p', 'Δ from baseline, exact permutation', C_CTRL, '^'),
          ('M5_RRcorr_delta_perm_p', 'RR-corrected Δ, exact permutation', '#5B8C3A', 'P')]
for i, (col, nm, cc, mk) in enumerate(series):
    v = -np.log10(d[col].values.astype(float))
    ax.scatter(v, y + (i - 2.5) * 0.12, color=cc, marker=mk, s=34, label=nm, zorder=3)
ax.axvline(-np.log10(0.05), color='k', ls='--', lw=1); ax.text(-np.log10(0.05) + 0.03, len(order) - 0.4, 'p = 0.05', fontsize=9)
ax.axvline(-np.log10(1 / 210), color=GREY, ls=':', lw=1)
ax.text(-np.log10(1 / 210) + 0.03, len(order) - 0.4, 'exact-perm floor 1/210', fontsize=9, color=GREY)
ax.set_yticks(y); ax.set_yticklabels([F[k][0] + f'  [{F[k][2]}]' for k in order])
ax.set_xlabel('−log10 p  (mid-sem star level in brackets)'); ax.set_ylim(-0.7, len(order))
ax.legend(fontsize=9, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.09), ncol=2)
ax.set_title('Week-6 group comparison: mid-sem method vs v2 mouse-level inference', fontsize=13)
fig.tight_layout()
savefig(fig, 'S13_midsem_pvalue_comparison')
print('done')
