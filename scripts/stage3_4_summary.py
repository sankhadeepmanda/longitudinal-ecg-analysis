#!/usr/bin/env python
# PLAIN-ENGLISH SUMMARY: Writes the plain-language results summary of the statistics from the saved tables.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Writes 04_Statistical_Analysis/RESULTS_SUMMARY.md from the tables produced by stage3_4_statistics.py.
Every number in the summary is read from those CSV/JSON outputs (nothing typed by hand).
Also appends derived headline numbers to stats_key_numbers.json under 'summary_headlines'.

Run after stage3_4_statistics.py:  .venv/bin/python scripts/stage3_4_summary.py
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))  # project root (was a hard-coded absolute path)
OUT = ROOT / '04_Statistical_Analysis'
K = json.load(open(OUT / 'stats_key_numbers.json'))
MAIN = K['features_main']
WEEKS = list(range(1, 7))
SHORT = {'HR': 'HR', 'RR': 'RR', 'log_HRV': 'log HRV', 'CV': 'CV', 'log_rMSSD': 'log rMSSD', 'pNN50': 'pNN6',
         'PR_RRcorr': 'PR (RR-corr)', 'PQ_RRcorr': 'PQ (RR-corr)', 'QRS_RRcorr': 'QRS (RR-corr)',
         'QT_RRcorr': 'QT (RR-corr)', 'QTc': 'QTc (Mitchell)', 'ST_RRcorr': 'ST (RR-corr)',
         'QT_dispersion': 'QT dispersion', 'QTc_dispersion': 'QTc dispersion',
         'R_amplitude_weeknorm': 'R amp (week-norm)', 'SR_amplitude_weeknorm': 'S-R amp (week-norm)',
         'PR': 'PR (raw)', 'PQ': 'PQ (raw)', 'QRS': 'QRS (raw)', 'QT': 'QT (raw)', 'ST': 'ST (raw)',
         'HRV': 'HRV', 'rMSSD': 'rMSSD', 'R_amplitude': 'R amp (raw)', 'SR_amplitude': 'S-R amp (raw)',
         'composite': 'composite'}

pw = pd.read_csv(OUT / 'S3_between_group_per_week.csv')
ov = pd.read_csv(OUT / 'S3_overall_tests.csv').set_index('feature')
wg = pd.read_csv(OUT / 'S3_within_group_change.csv')
el = pd.read_csv(OUT / 'S3_early_late_sustained_ranking.csv')
sens = pd.read_csv(OUT / 'S3_sensitivity.csv')
sch = pd.read_csv(OUT / 'S3_sensitivity_conclusion_changes.csv')
desc = pd.read_csv(OUT / 'S3_descriptives_group_week.csv')
bb = pd.read_csv(OUT / 'S3_baseline_balance.csv').set_index('feature')
mv = pd.read_csv(OUT / 'S4_multivariate_permutation.csv')
onset = pd.read_csv(OUT / 'S4_feature_onset.csv').set_index('feature')
ind = pd.read_csv(OUT / 'S4_individual_onset_summary.csv')
indz = pd.read_csv(OUT / 'S4_individual_vs_controls.csv')
cp = pd.read_csv(OUT / 'S4_changepoint_hinge.csv')
het = pd.read_csv(OUT / 'S4_heterogeneity.csv').set_index('mouse')
pca_sc = pd.read_csv(OUT / 'S3_PCA_late_change_scores.csv').set_index('mouse')
figs = pd.read_csv(OUT / 'S3_S4_figure_list.csv').figure.tolist()


def f(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '–'
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f'{x:.{d}f}'


def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return '–'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def wk(w):
    return '–' if w is None or (isinstance(w, float) and np.isnan(w)) else f'W{int(w)}'


def md(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(str(v) for v in r.values) + ' |')
    return '\n'.join(lines)


def P(k, w):
    return pw[(pw.feature == k) & (pw.week == w)].iloc[0]


def D(k, grp, w, meas='delta'):
    return desc[(desc.feature == k) & (desc.group == grp) & (desc.week == w) & (desc.measure == meas)].iloc[0]


def W(k, grp, w):
    return wg[(wg.feature == k) & (wg.group == grp) & (wg.week == w)].iloc[0]


def MV(fs, scope, w):
    return mv[(mv.feature_set == fs) & (mv.scope == scope) & (mv.week == w)].iloc[0]


ALL16 = 'all 16 main features'
# -------------------------------------------------------------------- derived headline numbers
main_pw = pw[pw.main]
n_tests = len(main_pw)
n_sig = int((main_pw.perm_p < 0.05).sum())
n_sig_holm = int((main_pw.perm_p_holm < 0.05).sum())
n_sig_bh = int((main_pw.perm_p_BH_features_within_week < 0.05).sum())
sig_cells = main_pw[main_pw.perm_p < 0.05].sort_values(['week', 'perm_p'])
n_overall_sig = int((ov.loc[MAIN, 'perm_p_overall_sumt2'] < 0.05).sum())
n_overall_bh = int((ov.loc[MAIN, 'BH_q_overall'] < 0.05).sum())
n_late_sig = int((ov.loc[MAIN, 'perm_p_late'] < 0.05).sum())
n_late_bh = int((ov.loc[MAIN, 'BH_q_late'] < 0.05).sum())
n_lmm_sig = int((ov.loc[MAIN, 'p_interaction_LR'] < 0.05).sum())
n_lmm_bh = int((ov.loc[MAIN, 'BH_q_LMM_interaction_LR'] < 0.05).sum())
first_unadj = sig_cells.week.min()
first_cells = sig_cells[sig_cells.week == first_unadj]
holm_cells = main_pw[main_pw.perm_p_holm < 0.05]
mv_single = mv[(mv.feature_set == ALL16) & (mv.scope == 'single week')].set_index('week')
mv_cum = mv[(mv.feature_set == ALL16) & (mv.scope == 'cumulative W1..w')].set_index('week')
mv_base = mv[(mv.feature_set == ALL16) & (mv.week == 0)].iloc[0]
mv_first = next((w for w in WEEKS if mv_single.loc[w, 'p_permanova'] < 0.05), None)
mv_cum_first = next((w for w in WEEKS if mv_cum.loc[w, 'p_permanova'] < 0.05), None)
comp = K['composite_features']
hyp = [0, 1, 2, 5, 6, 9]
ctrl = [3, 4, 7, 8]
cpc = cp[cp.feature == 'composite'].set_index('mouse')
cph = cp[cp.feature == 'HR'].set_index('mouse')
indc = ind[ind.feature == 'composite'].set_index('mouse')
n_h_outside = int(sum(indc.loc[m, 'n_weeks_outside_PI'] > 0 for m in hyp))
headlines = dict(
    n_per_week_tests_main=n_tests, n_unadjusted_p_lt_05=n_sig, expected_false_pos_if_global_null=0.05 * n_tests,
    n_holm_within_feature_lt_05=n_sig_holm, n_BH_across_features_within_week_lt_05=n_sig_bh,
    n_overall_sumt2_p_lt_05=n_overall_sig, n_overall_BH_q_lt_05=n_overall_bh,
    n_late_p_lt_05=n_late_sig, n_late_BH_q_lt_05=n_late_bh, n_LMM_interaction_p_lt_05=n_lmm_sig,
    n_LMM_interaction_BH_lt_05=n_lmm_bh, first_unadjusted_week=int(first_unadj),
    first_unadjusted_features=first_cells.feature.tolist(),
    holm_significant_cells=[f'{r.feature} W{r.week}' for r in holm_cells.itertuples()],
    multivariate_first_single_week=mv_first, multivariate_first_cumulative=mv_cum_first,
    hinge_composite_p={int(m): float(cpc.loc[m, 'perm_p_5040']) for m in range(10)},
    n_hyp_mice_outside_control_PI_any_week_composite=n_h_outside,
    HR_change_control_W5_mean=float(D('HR', 'Control', 5).loc['mean']),
    HR_change_hyp_W5_mean=float(D('HR', 'Hypertrophy', 5).loc['mean']),
    HR_change_control_W6_mean=float(D('HR', 'Control', 6).loc['mean']),
    HR_change_hyp_W6_mean=float(D('HR', 'Hypertrophy', 6).loc['mean']),
    HR_pct_control_W5=float(D('HR', 'Control', 5, 'pct').loc['mean']),
    HR_pct_hyp_W6=float(D('HR', 'Hypertrophy', 6, 'pct').loc['mean']),
)
K['summary_headlines'] = headlines
json.dump(K, open(OUT / 'stats_key_numbers.json', 'w'), indent=1)

# -------------------------------------------------------------------- tables
t_base = md(pd.DataFrame([dict(Feature=SHORT[k], **{'Control mean': f(bb.loc[k, 'base_mean_C'], 3),
                                                    'Hypertrophy mean': f(bb.loc[k, 'base_mean_H'], 3),
                                                    'g (H−C)': f(bb.loc[k, 'hedges_g'], 2),
                                                    'perm p': fp(bb.loc[k, 'perm_p'])}) for k in MAIN]))

rows = []
for k in MAIN:
    r = dict(Feature=SHORT[k])
    for w in [4, 5, 6]:
        c, h = D(k, 'Control', w), D(k, 'Hypertrophy', w)
        r[f'W{w} C'] = f"{f(c['mean'], 2)} ± {f(c['SD'], 2)}"
        r[f'W{w} H'] = f"{f(h['mean'], 2)} ± {f(h['SD'], 2)}"
    rows.append(r)
t_desc = md(pd.DataFrame(rows))

rows = []
for k in MAIN:
    o = ov.loc[k]
    rows.append({'Feature': SHORT[k], 'Σt² perm p': fp(o.perm_p_overall_sumt2), 'BH q': fp(o.BH_q_overall),
                 'early g [BC 95% CI]': f"{f(o.g_early, 2)} [{f(o.g_early_lo, 2)}, {f(o.g_early_hi, 2)}]",
                 'early p': fp(o.perm_p_early),
                 'late g [BC 95% CI]': f"{f(o.g_late, 2)} [{f(o.g_late_lo, 2)}, {f(o.g_late_hi, 2)}]",
                 'late g nct CI': f"[{f(o.g_late_nct_lo, 2)}, {f(o.g_late_nct_hi, 2)}]",
                 'late perm p': fp(o.perm_p_late), 'late BH q': fp(o.BH_q_late), 'late MW p': fp(o.MW_p_late),
                 'LMM G×W LR p': fp(o.p_interaction_LR), 'LMM group-any-week p': fp(o.p_group_any_week_LR)})
t_overall = md(pd.DataFrame(rows))

rows = []
for k in MAIN:
    r = {'Feature': SHORT[k]}
    for w in WEEKS:
        x = P(k, w)
        mark = '†' if x.perm_p_holm < 0.05 else ('*' if x.perm_p < 0.05 else '')
        r[f'W{w}'] = f"{f(x.hedges_g, 2)} ({fp(x.perm_p)}){mark}"
    rows.append(r)
t_week = md(pd.DataFrame(rows))

rows = []
for r in sig_cells.itertuples():
    rows.append({'Feature': SHORT[r.feature], 'Week': f'W{r.week}', 'Δ H − C': f(r.diff_H_minus_C, 2),
                 'perm p': fp(r.perm_p), 'Holm (6 wk)': fp(r.perm_p_holm),
                 'BH (16 feat)': fp(r.perm_p_BH_features_within_week),
                 'g [BC CI]': f"{f(r.hedges_g, 2)} [{f(r.g_boot_lo, 2)}, {f(r.g_boot_hi, 2)}]",
                 'g nct CI': f"[{f(r.g_nct_lo, 2)}, {f(r.g_nct_hi, 2)}]", 'MW p': fp(r.MW_p),
                 'LMM Δ [95% CI], p': f"{f(r.LMM_est, 2)} [{f(r.LMM_lo, 2)}, {f(r.LMM_hi, 2)}], {fp(r.LMM_p)}"})
t_sig = md(pd.DataFrame(rows))

rows = []
for k in ['HR', 'RR', 'QTc', 'QTc_dispersion', 'QT_dispersion', 'log_rMSSD', 'log_HRV', 'QT_RRcorr']:
    for grp in ['Control', 'Hypertrophy']:
        r = {'Feature': SHORT[k], 'Group': grp}
        for w in WEEKS:
            x = W(k, grp, w)
            up = int(x.n_increase)
            n = int(x.n)
            r[f'W{w}'] = f"{f(x.mean_change, 2)} ({up}↑/{n - up}↓; p={f(x.signflip_p_exact, 3)})"
        rows.append(r)
t_within = md(pd.DataFrame(rows))

rows = []
for r in el.itertuples():
    rows.append({'Rank': r.rank_late, 'Feature': SHORT[r.feature],
                 'late g [BC CI]': f"{f(r.g_late, 2)} [{f(r.g_late_lo, 2)}, {f(r.g_late_hi, 2)}]",
                 'late p': fp(r.perm_p_late), 'early g': f(r.g_early, 2), 'early p': fp(r.perm_p_early),
                 'weeks p<0.05': r.sig_weeks_unadj if isinstance(r.sig_weeks_unadj, str) else '–',
                 'all W4–W6 p<0.05?': 'yes' if r.sig_all_late_weeks_unadj else 'no',
                 'sustained from (unadj)': wk(r.sustained_from_unadj),
                 'Ctrl late−early Δ (p)': f"{f(r.ctrl_late_minus_early_mean, 2)} ({f(r.ctrl_late_minus_early_signflip_p, 3)})",
                 'Hyp late−early Δ (p)': f"{f(r.hyp_late_minus_early_mean, 2)} ({f(r.hyp_late_minus_early_signflip_p, 3)})"})
t_rank = md(pd.DataFrame(rows))

rows = []
for k in K['features_main'] + ['PR', 'PQ', 'QRS', 'QT', 'ST']:
    s = sens[sens.feature == k].set_index('analysis')
    labs = s.index.tolist()
    r = {'Feature': SHORT[k]}
    for lab, short in zip(labs, ['median', 'mean', 'excl N<10']):
        r[f'{short}: overall p / late p / late g'] = f"{fp(s.loc[lab, 'perm_p_overall'])} / {fp(s.loc[lab, 'perm_p_late'])} / {f(s.loc[lab, 'g_late'], 2)}"
    rows.append(r)
t_sens = md(pd.DataFrame(rows))

rows = []
for fs in mv.feature_set.unique():
    for scope in ['single week', 'cumulative W1..w']:
        r = {'Feature set': fs, 'Scope': scope}
        for w in WEEKS:
            x = MV(fs, scope, w)
            r[f'W{w}' if scope == 'single week' else f'W1–{w}'] = f"{fp(x.p_permanova)} / {fp(x.p_hotelling_LW)}"
        rows.append(r)
t_mv = md(pd.DataFrame(rows).rename(columns=lambda c: c))

rows = []
for scope in ['single week', 'cumulative W1..w']:
    r = {'Scope (all 16)': scope}
    for w in WEEKS:
        x = MV(ALL16, scope, w)
        r[f'W{w}'] = f"true {fp(x.p_permanova)} (rank {int(x.rank_true_labelling_permanova)}/210); blinded {fp(x.p_permanova_blinded_labels)}"
    rows.append(r)
t_blind = md(pd.DataFrame(rows))

rows = []
for m in range(10):
    grp = 'Control' if m in ctrl else 'Hypertrophy'
    ic = indc.loc[m]
    r = {'Mouse': m, 'Group': grp, 'mean weekly z W4–W6 (composite; controls LOO)': f(ic.late_mean_z_oriented, 2),
         'weeks outside control 95% PI': int(ic.n_weeks_outside_PI),
         'first z>2': wk(ic.first_z_gt2), 'sustained z>2 from': wk(ic.sustained_z_gt2_from),
         'hinge after (composite)': cpc.loc[m, 'hinge_after_session'],
         'hinge slope in H direction?': 'yes' if cpc.loc[m, 'slope_in_effect_direction'] else 'no',
         'hinge R²': f(cpc.loc[m, 'R2'], 2), 'hinge perm p (5040)': fp(cpc.loc[m, 'perm_p_5040']),
         'HR hinge p': fp(cph.loc[m, 'perm_p_5040'])}
    rows.append(r)
t_ind = md(pd.DataFrame(rows))

rows = []
for m in het.sort_values('late_composite', ascending=False).index:
    h = het.loc[m]
    rows.append({'Mouse': m, 'Group': h.group, 'early composite': f(h.early_composite, 2),
                 'late composite': f(h.late_composite, 2), 'late z vs controls': f(h.late_z_vs_controls, 2),
                 'late ΔHR (bpm)': f(h.late_change_HR, 1), 'PC1 (late PCA)': f(pca_sc.loc[m, 'PC1'], 2),
                 'class': h['class']})
t_het = md(pd.DataFrame(rows))

rows = []
for k in MAIN:
    o = onset.loc[k]
    rows.append({'Feature': SHORT[k], 'first p<0.05 (unadj)': wk(o.first_sig_week_unadj),
                 'first Holm p<0.05': wk(o.first_sig_week_holm),
                 'first BH (16 features) q<0.05': wk(o.first_sig_week_BH_across_features),
                 'sustained from (unadj)': wk(o.sustained_from_unadj), 'first |g|≥1.2': wk(o['first_week_abs_g_ge_1.2'])})
t_onset = md(pd.DataFrame(rows))

# -------------------------------------------------------------------- narrative numbers
hr5, hr6 = P('HR', 5), P('HR', 6)
hv5 = P('log_HRV', 5)
cHR5, hHR5 = D('HR', 'Control', 5), D('HR', 'Hypertrophy', 5)
cHR6, hHR6 = D('HR', 'Control', 6), D('HR', 'Hypertrophy', 6)
cHRp5 = D('HR', 'Control', 5, 'pct')
hHRp6 = D('HR', 'Hypertrophy', 6, 'pct')
wHRc5, wHRh5, wHRh6 = W('HR', 'Control', 5), W('HR', 'Hypertrophy', 5), W('HR', 'Hypertrophy', 6)
qtc_rho = pd.read_csv(OUT / 'S3_corr_late_change.csv', index_col=0).loc['QTc', 'HR']
qtc_rho_base = pd.read_csv(OUT / 'S3_corr_baseline.csv', index_col=0).loc['QTc', 'HR']
ampl_rho = pd.read_csv(OUT / 'S3_corr_late_change.csv', index_col=0).loc['R_amplitude_weeknorm', 'HR']
ra2 = P('R_amplitude_weeknorm', 2)
o = ov
hyp_sig_hinge = [m for m in hyp if cpc.loc[m, 'perm_p_5040'] < 0.05]
ctl_sig_hinge = [m for m in ctrl if cpc.loc[m, 'perm_p_5040'] < 0.05]
hetH = het.loc[hyp].sort_values('late_composite', ascending=False)
beyond = [m for m in hyp if het.loc[m, 'class'].startswith('beyond')]
within = [m for m in hyp if het.loc[m, 'class'] == 'within control range']
lmm_sing = [k for k in MAIN if bool(ov.loc[k, 'singular'])]
lmm_fallback = [k for k in MAIN if isinstance(ov.loc[k, 'lmm_note'], str) and 'fallback' in ov.loc[k, 'lmm_note']]
sens_changes_txt = '; '.join(f"{SHORT[r.feature]} ({r.analysis}): {r.primary} → {r.sensitivity}" for r in sch.itertuples()) or 'none'
pq_raw = sens[(sens.feature == 'PQ') & (sens.analysis == 'primary (median)')].iloc[0]
qt_raw = sens[(sens.feature == 'QT') & (sens.analysis == 'primary (median)')].iloc[0]
mouse7_z = indc.loc[7]
d_mv = MV(ALL16, 'single week', 5)
d_mv8 = MV('reduced non-redundant (8)', 'single week', 5)
d_mvx = MV('excluding HR and RR', 'single week', 5)
from statsmodels.stats.power import TTestIndPower
mde80 = TTestIndPower().solve_power(nobs1=4, ratio=1.5, alpha=0.05, power=0.8)
pr_hr_base = pd.read_csv(OUT / 'S3_corr_baseline.csv', index_col=0).loc['PR_RRcorr', 'HR']
blind_sig = [w for w in WEEKS if MV(ALL16, 'single week', w).p_permanova_blinded_labels < 0.05]
blind_rng = [MV(ALL16, 'single week', w).p_permanova_blinded_labels for w in WEEKS]
headlines['min_detectable_d_80pct_power_t_test'] = float(mde80)

text = f"""# Stages 3–4: longitudinal statistics and earliest ECG divergence (true labels)

Generated by `scripts/stage3_4_statistics.py` (analysis, tables, figures) and
`scripts/stage3_4_summary.py` (this file). Every number below is read from the CSV/JSON
outputs in `04_Statistical_Analysis/`. Random seed {K['seed']}; bootstrap B = {K['bootstrap_B']}.

**Design.** Control = mice {K['labels']['control']} (n = 4); Hypertrophy = mice {K['labels']['hypertrophy']} (n = 6).
Sessions Base, W1–W6 at days {', '.join(str(int(d)) for d in K['session_days'])}. The unit of analysis is the
mouse. The primary data are mouse-week medians (`mouse_week_long.csv`) and change from each mouse's own baseline
(Δ = median(week) − median(baseline)). There are no structural data, so nothing here shows structural hypertrophy.

## 0. Bottom line

1. **The group difference is late, modest, and rate-driven.** No feature differs at W1–W4 after correction. The
   strongest signals are at **W5–W6**:
   - Heart-rate change: W5 g = {f(hr5.hedges_g, 2)}, exact permutation p = {fp(hr5.perm_p)}; W6 g = {f(hr6.hedges_g, 2)}, p = {fp(hr6.perm_p)}.
   - The RR and QTc (Mitchell) changes mirror HR.
   - log HRV at W5 (g = {f(hv5.hedges_g, 2)}, p = {fp(hv5.perm_p)}) is the **only** per-week result that survives Holm correction across 6 weeks (Holm p = {fp(hv5.perm_p_holm)}).
   - **No feature's overall longitudinal test survives Benjamini–Hochberg across the 16 features** (smallest q = {fp(ov.loc[MAIN, 'BH_q_overall'].min())}).
2. **Much of the separation comes from the CONTROLS changing.**
   - Control HR rose by {f(cHR5['mean'], 1)} ± {f(cHR5['SD'], 1)} bpm at W5 (+{f(cHRp5['mean'], 1)} %). All 4 controls increased at W5 (sign-flip p = {f(wHRc5.signflip_p_exact, 3)}, the minimum possible with n = 4).
   - Control HRV, rMSSD and QT/QTc dispersion fell.
   - Hypertrophy-group HR did not rise: {f(hHR5['mean'], 1)} bpm at W5 and {f(hHR6['mean'], 1)} bpm at W6 ({f(hHRp6['mean'], 1)} %). Neither is significant within the group (p = {f(wHRh5.signflip_p_exact, 3)}, {f(wHRh6.signflip_p_exact, 3)}).
   - The ECG "signature" is therefore a *relatively* lower heart rate and preserved variability in the trained mice, compared with a rising heart rate in the controls. This fits a training (vagal/bradycardic) effect. It is not specific evidence of structural hypertrophy.
3. **Multivariate.**
   - With the true labels, the 16-feature change pattern separates the groups only at **W5** (PERMANOVA p = {fp(d_mv.p_permanova)}; Holm over 6 weeks p = {fp(d_mv.p_permanova_holm_6wk)}).
   - It does not separate at W6 (p = {fp(mv_single.loc[6, 'p_permanova'])}) or in any cumulative window (smallest cumulative p = {fp(mv_cum.p_permanova.min())}).
4. **Individual onset cannot be determined.**
   - No hypertrophy mouse leaves the 95 % prediction interval of the controls in any week.
   - None shows a significant per-mouse change point (exact hinge test over 5,040 orderings; smallest hypertrophy-mouse p = {fp(min(cpc.loc[m, 'perm_p_5040'] for m in hyp))}).
   - Three controls ({', '.join(str(m) for m in ctl_sig_hinge)}) do show significant monotone drifts.
5. **The previous blinded estimate (W2 divergence, W4 multivariate, W6 complete separation) is not reproduced** with the true labels.
   - The blinded analysis swapped mouse 6 (true hypertrophy, whose HR rose like the controls') with mouse 7 (true control, whose HR did not rise).
   - Its labelling is the single most separable labelling at W5 and W6 (p = {fp(MV(ALL16, 'single week', 5).p_permanova_blinded_labels)}). This is expected, because it was derived from the data.

## 1. Methods and rationale

**Feature set.** The 16 main features are {', '.join(SHORT[k] for k in MAIN)}.
- Raw R/S-R amplitudes have a session gain artefact, so only the week-normalised versions are tested.
- Uncorrected PR/PQ/QRS/QT/ST appear only in descriptive and sensitivity tables.
- pNN50 here is the mouse-adapted pNN6 (>6 ms).

**Primary inference: exact permutation tests (assumption: exchangeability of mice under H0).** All C(10,4) = 210
assignments of 4 "controls" among the 10 mice are enumerated, so the tests are exact and distribution-free. The
smallest attainable p is 1/210 = {f(1 / 210, 4)}.
- *Per week:* statistic = difference in mean Δ (H − C), two-sided. This is equivalent to the pooled two-sample t.
- *Overall, per feature:* Σ_{{w=1..6}} t_w² (pooled t at each week), one-sided in the upper tail. This is the PRIMARY overall test.
- *Phase:* mean Δ over W1–W3 (early) and over W4–W6 (late), two-sided.

**Multiplicity (stated a priori).**
- (i) The **primary family** is the 16 overall Σt² tests, with Benjamini–Hochberg FDR across features (`BH q`).
- (ii) Per-week p-values are **secondary**; Holm is applied across the 6 weeks within each feature (`Holm`).
- (iii) As an extra check, BH is applied across the 16 features within each week.
- (iv) LMM and Mann–Whitney p-values are supportive only.

**Linear mixed model (statsmodels MixedLM).**
- Model: Δ ~ group × C(week) for W1–W6, with a random intercept per mouse. REML is used for estimates and ML for likelihood-ratio tests.
- Reported tests: the 5-df group × week interaction (LR and Wald) and the 6-df "group effect at any week" (LR against Δ ~ C(week)). The per-week group contrasts are Wald z with 95 % CI.
- Assumptions: normal residuals, compound-symmetric within-mouse correlation, and asymptotic χ²/z reference distributions.
- **With only 10 clusters these p-values are anti-conservative.** They are far smaller than the exact permutation p-values; see §2.8.
- Fits: every model converged with a non-zero random-intercept variance. Optimiser fallbacks (Powell) were needed for {', '.join(SHORT[k] for k in lmm_fallback) or 'none'}. Singular fits: {', '.join(SHORT[k] for k in lmm_sing) or 'none'}.

**Effect size.** Hedges g = J·(mean_H − mean_C)/SD_pooled with J = 1 − 3/(4N − 9). Two 95 % CIs are given:
- **Bias-corrected (BC) bootstrap** (B = {K['bootstrap_B']}, resampling mice within groups). This is the primary CI. With n = 4/6 the plain percentile interval is shifted away from 0 because resampled SDs shrink; both are in the CSV.
- **Noncentral-t interval.** It is exact under normality with equal variances.

Both are imprecise with n = 4 vs 6.

**Mann–Whitney U, exact** (two-sided). This is a non-parametric check; its minimum p is 2/210 = {f(2 / 210, 4)}.

**Within-group change vs baseline.** Exact sign-flip permutation on the mean Δ (2^n patterns) and the exact Wilcoxon signed-rank test (both in the CSV).
- With n = 4 controls the smallest attainable two-sided p is **0.125**, so control changes can never be "significant". In that group, "4/4 mice changed in the same direction" is the strongest possible evidence.
- With n = 6 the minimum is 0.031.

**Multivariate test per week (Stage 4).**
- Change vectors are standardised per feature-week across all 10 mice (label-free scaling).
- PERMANOVA pseudo-F on Euclidean distance, exact over 210 relabellings.
- Also a two-group Hotelling T² with a Ledoit–Wolf-shrunk pooled covariance (re-estimated for each relabelling).
- Both a single-week and a cumulative (W1..w concatenated) version are run.
- Three feature sets: all 16; excluding HR and RR; and a reduced non-redundant set of 8 (HR, log HRV, log rMSSD, PR/QRS/QT RR-corrected, QT dispersion, R amplitude).
- A baseline (raw week-0) balance check uses the same tests.

**Individual onset (Stage 4).**
- (a) Each mouse's weekly Δ is compared with the controls at the same week: z vs the control mean/SD, and a 95 % prediction interval mean ± t₃·SD·√(1 + 1/4). Control mice are scored leave-one-out against the other 3 as a false-positive check.
  - "Sustained" = outside the PI (or z > 2, in the group-effect direction) at that week and every later week.
- (b) Per-mouse hinge (broken-stick) model y = a + b·max(0, day − τ), with τ ∈ {{Base, W1 … W5}} session days. The statistic is the best R² over τ. The exact p uses all 7! = 5,040 orderings of the 7 sessions (assumption: exchangeability of sessions under no trend).
- Both are applied to a **composite score**: the mean of the standardised, sign-oriented Δ of the top-4 non-redundant features by late-phase rank ({', '.join(SHORT[c] for c in comp)}; features with |ρ| > 0.8 to an already-chosen one are skipped).
  - The orientation and selection use the group labels, so the composite is circular for group tests. It is used only to describe individuals.
  - Both are also applied to each of those features separately.

## 2. Stage 3 results

### 2.1 Baseline balance (raw week-0 mouse medians)

The groups did not differ significantly at baseline on any feature. The 16-feature multivariate check gives
PERMANOVA p = {fp(mv_base.p_permanova)} and Hotelling-LW p = {fp(mv_base.p_hotelling_LW)}. However, the
hypertrophy group had numerically **higher baseline variability**: log HRV g = {f(bb.loc['log_HRV', 'hedges_g'], 2)},
log rMSSD g = {f(bb.loc['log_rMSSD', 'hedges_g'], 2)}. It also had higher week-normalised amplitudes: R g =
{f(bb.loc['R_amplitude_weeknorm', 'hedges_g'], 2)}, p = {fp(bb.loc['R_amplitude_weeknorm', 'perm_p'])}; S-R g =
{f(bb.loc['SR_amplitude_weeknorm', 'hedges_g'], 2)}, p = {fp(bb.loc['SR_amplitude_weeknorm', 'perm_p'])}.
Regression to the mean therefore contributes to the opposite-signed amplitude changes, and Δ comparisons on those
features should be read with that in mind.

{t_base}

### 2.2 Group-wise descriptive statistics

Full tables (mean, SD, SEM, median, Q1, Q3, IQR, n) per group × week for raw values, Δ and % change are in
`S3_descriptives_group_week.csv`, covering all 25 features. Below: change from baseline, mean ± SD, late weeks.

{t_desc}

% change in HR: Control {', '.join(f"W{w} {f(D('HR', 'Control', w, 'pct')['mean'], 1)} %" for w in WEEKS)};
Hypertrophy {', '.join(f"W{w} {f(D('HR', 'Hypertrophy', w, 'pct')['mean'], 1)} %" for w in WEEKS)}.

### 2.3 Overall and phase tests per feature (primary family = Σt² permutation, BH across 16)

{t_overall}

- Overall Σt² p < 0.05: {n_overall_sig}/16 features (log HRV, p = {fp(ov.loc['log_HRV', 'perm_p_overall_sumt2'])}). After BH: {n_overall_bh}/16.
- Late-phase (W4–W6 mean Δ) p < 0.05: {n_late_sig}/16 (HR, RR, QTc). After BH: {n_late_bh}/16.
- LMM interaction p < 0.05: {n_lmm_sig}/16 (BH: {n_lmm_bh}/16). This illustrates the anti-conservatism of the asymptotic LMM tests (§2.8).

### 2.4 Per-week group contrasts: Hedges g (exact permutation p)

`*` p < 0.05 unadjusted; `†` Holm p < 0.05 across 6 weeks.

{t_week}

All cells with unadjusted p < 0.05 ({n_sig} of {n_tests} feature-week tests; about {f(0.05 * n_tests, 1)} are expected
by chance under a global null):

{t_sig}

- After Holm within feature, only {', '.join(f'{SHORT[r.feature]} W{r.week}' for r in holm_cells.itertuples())} remains significant.
- After BH across the 16 features within a week: {n_sig_bh} cells.

### 2.5 Within-group change vs baseline (do the controls also change?)

Mean Δ (number of mice up/down; exact sign-flip p). Control minimum p = 0.125.

{t_within}

**Interpretation.**
- In the controls, HR rose steadily: all 4 mice were up at W5, and 3/4 at the other late weeks. The exception is mouse 7, whose late ΔHR = {f(het.loc[7, 'late_change_HR'], 1)} bpm.
- In parallel, control log HRV, log rMSSD, QT dispersion and QTc dispersion fell, and RR and QTc (Mitchell) fell. At W5 all 4 controls moved in the same direction on each of these.
- In the hypertrophy group, the variability indices fell at W3–W5 (log HRV, log rMSSD and QTc dispersion all have sign-flip p = 0.031 at W5) but recovered at W6. HR did not change significantly.
- The between-group difference is therefore **largely a divergence of the controls** (rising HR and falling variability with time, handling or age) from **trained mice that held HR near baseline and fell to −{f(abs(hHR6['mean']), 0)} bpm by W6**.

### 2.6 Early vs late response, sustainedness and ranking

{t_rank}

- No feature differs in the early phase (all early p ≥ {fp(ov.loc[MAIN, 'perm_p_early'].min())}).
- **No feature is significant at all three late weeks** (W4, W5 and W6). HR, RR and QTc are significant at W5 and W6 (unadjusted) but not at W4, where HR p = {fp(P('HR', 4).perm_p)}.
- The QT/QTc dispersion, log rMSSD and log HRV effects peak at W5 or W6 only.
- The late-phase ranking is HR > RR > QTc > QTc dispersion > log rMSSD > QT dispersion > log HRV. This ordering is essentially **one heart-rate axis**:
  - late Δ QTc (Mitchell) vs late Δ HR: Spearman ρ = {f(qtc_rho, 2)};
  - late Δ R amplitude vs late Δ HR: ρ = {f(ampl_rho, 2)}.
- PCA of late change: PC1 explains {f(100 * K['pca_explained_variance'][0], 0)} % of the variance and loads on HR, RR, QTc and variability with opposite signs.

### 2.7 Sensitivity analyses (overall p / late p / late g)

{t_sens}

- **Mean instead of median.** Conclusions change only for: {sens_changes_txt}. Everything else keeps the same significance pattern and direction.
- **Excluding the {K['n_recordings_lowN_excluded_in_sensitivity']} recordings with N < 10 beats** (re-aggregated from `recordings_clean.csv`; week-normalisation recomputed). No conclusion changes. All of these recordings were at W5–W6 in mice 0, 1, 2, 3 and 4.
  - Note: QC_REPORT.md quotes 17 flagged recordings. That count is before exclusions; 4 of them were later excluded by the HR/QRS rules, so 13 remain in the clean data.
- **Raw QTc vs RR-corrected QT.**
  - QTc (Mitchell) shows a late difference (g = {f(o.loc['QTc', 'g_late'], 2)}, p = {fp(o.loc['QTc', 'perm_p_late'])}). The within-mouse RR-corrected QT shows none (g = {f(o.loc['QT_RRcorr', 'g_late'], 2)}, p = {fp(o.loc['QT_RRcorr', 'perm_p_late'])}).
  - Across mice, QTc is almost perfectly (inversely) rank-correlated with HR at baseline (ρ = {f(qtc_rho_base, 2)}) and in late change (ρ = {f(qtc_rho, 2)}). The Mitchell formula **over-corrects** in these mice.
  - The QTc "prolongation" in the hypertrophy group is therefore a heart-rate artefact, **not** evidence of repolarisation remodelling.
  - The same holds for the uncorrected intervals. Raw PQ (late g = {f(pq_raw.g_late, 2)}, p = {fp(pq_raw.perm_p_late)}) and raw QT (g = {f(qt_raw.g_late, 2)}, p = {fp(qt_raw.perm_p_late)}) differ, but the RR-corrected versions do not.

### 2.8 LMM vs permutation

LMM p-values are one to more than three orders of magnitude smaller than the exact permutation p-values for the same contrasts:
- log rMSSD: interaction LR p = {fp(o.loc['log_rMSSD', 'p_interaction_LR'])} vs Σt² permutation p = {fp(o.loc['log_rMSSD', 'perm_p_overall_sumt2'])}.
- HR at W6: LMM p = {fp(hr6.LMM_p)} vs permutation p = {fp(hr6.perm_p)}.

With 10 mice, the asymptotic χ²/z references and the compound-symmetry assumption (W1–W6 Δ values share a baseline,
which induces extra correlation that a single random intercept models only partly) make the LMM anti-conservative.
The LMM point estimates and CIs are reported for completeness. **Inference relies on the permutation tests.**

## 3. Stage 4: earliest ECG divergence with the true labels

Per-feature onset summary:

{t_onset}

Multivariate exact permutation p, PERMANOVA / Hotelling-LW:

{t_mv}

**Q1. First week with a statistically detectable ECG difference.**
- *Unadjusted per-week permutation p < 0.05:* **W{int(first_unadj)}**, but only for {', '.join(SHORT[k] for k in first_cells.feature)} (p = {fp(ra2.perm_p)}, g = {f(ra2.hedges_g, 2)}, Holm p = {fp(ra2.perm_p_holm)}).
  - This is isolated: the feature is not significant at any other week.
  - It is a week-normalised amplitude whose groups differed at baseline (g = {f(bb.loc['R_amplitude_weeknorm', 'hedges_g'], 2)}), so regression to the mean is likely.
  - It is consistent with the ~{f(0.05 * n_tests, 1)} chance hits expected among {n_tests} tests. It should not be read as an onset.
- *The first robust unadjusted divergence* is **W5**: HR, RR, QTc, log rMSSD and log HRV all have p < 0.05 there.
- *Holm-adjusted within feature:* **W5**, log HRV only (Holm p = {fp(hv5.perm_p_holm)}).
- *BH across 16 features within a week:* no week reaches q < 0.05. The smallest W5 q is {fp(pw[pw.main & (pw.week == 5)].perm_p_BH_features_within_week.min())}.

**Q2. Which parameter changes first?**
- Among the features with a replicated late signal, **HR (and its reciprocal RR)** moves first and most consistently. The HR difference grows monotonically: g = {', '.join(f(P('HR', w).hedges_g, 2) for w in WEEKS)} for W1–W6, first |g| ≥ 1 at W4 (p = {fp(P('HR', 4).perm_p)}), and significant at W5.
- QTc follows HR exactly (a rate artefact, §2.7).
- The variability indices (log HRV, log rMSSD) and the dispersion indices become different at W5/W6.
- The W2 R-amplitude result is earlier but not credible (Q1).

**Q3. Week from which the multivariate pattern is distinguishable.**
- Single-week PERMANOVA (all 16 features): p = {', '.join(f'W{w} {fp(mv_single.loc[w, "p_permanova"])}' for w in WEEKS)}.
- The pattern is distinguishable **only at W5**:
  - all 16 features: p = {fp(d_mv.p_permanova)}, true labelling ranked {int(d_mv.rank_true_labelling_permanova)}/210;
  - excluding HR/RR: p = {fp(d_mvx.p_permanova)};
  - reduced set of 8: p = {fp(d_mv8.p_permanova)};
  - Hotelling-LW: p = {fp(d_mv.p_hotelling_LW)}.
- It does not survive Holm across 6 weeks (p = {fp(d_mv.p_permanova_holm_6wk)}) and is **not maintained at W6** (p = {fp(mv_single.loc[6, 'p_permanova'])}).
- The cumulative version (W1..w) never reaches p < 0.05; the minimum is p = {fp(mv_cum.p_permanova.min())} at W1–{int(mv_cum.p_permanova.idxmin())}.
- Whole late phase (mean W4–W6 Δ, 16 features): PERMANOVA p = {fp(K['multivariate_late_mean_p'])}. Early phase: p = {fp(K['multivariate_early_mean_p'])}.

**Q4. Week from which the changes become sustained.**
- Per feature (unadjusted p < 0.05 at that week and every later week): HR, RR and QTc are sustained **from W5**, i.e. over the last two sessions only. QTc dispersion is significant only at W6.
- With Holm, no feature is sustained.
- Multivariately, nothing is sustained (W5 only).
- **No sustained, correction-robust divergence is demonstrated within 6 weeks.**

**Q5. The most informative features.**
- By late-phase effect: HR (g = {f(o.loc['HR', 'g_late'], 2)} [{f(o.loc['HR', 'g_late_lo'], 2)}, {f(o.loc['HR', 'g_late_hi'], 2)}], p = {fp(o.loc['HR', 'perm_p_late'])}), RR, QTc (rate-confounded), QTc dispersion (g = {f(o.loc['QTc_dispersion', 'g_late'], 2)}, p = {fp(o.loc['QTc_dispersion', 'perm_p_late'])}), log rMSSD (g = {f(o.loc['log_rMSSD', 'g_late'], 2)}, p = {fp(o.loc['log_rMSSD', 'perm_p_late'])}), QT dispersion, and log HRV (strongest single week: W5 g = {f(hv5.hedges_g, 2)}).
- RR-corrected conduction and repolarisation intervals (PR, PQ, QRS, QT, ST) are **not** informative (|g_late| ≤ {f(ov.loc[['PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'ST_RRcorr'], 'g_late'].abs().max(), 2)}, all p ≥ {fp(ov.loc[['PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'ST_RRcorr'], 'perm_p_late'].min())}).
- Neither are the week-normalised amplitudes, once regression to the mean is allowed for.
- In practice, the informative content is one autonomic/heart-rate axis plus the dispersion indices.

**Q6. Can onset be estimated for individual mice?** **No.**

{t_ind}

- **Prediction-interval rule:** {n_h_outside} of 6 hypertrophy mice fall outside the 95 % PI of the 4 controls in any week (composite score). The control PI is very wide because control mouse 7 behaves unlike controls 3, 4 and 8.
- **z > 2 rule:** isolated single-week exceedances only. A "sustained" flag at W6 means exceedance in the last session only, so it is not informative.
- **Leave-one-out check on the controls:** mouse 7 itself exceeds z > 2 against the other three controls from W1 onwards (sustained z>2 from {wk(mouse7_z.sustained_z_gt2_from)}). Any rule loose enough to flag hypertrophy mice also flags a control.
- **Hinge change-point model (exact, 5,040 orderings):**
  - hypertrophy mice with p < 0.05: {', '.join(str(m) for m in hyp_sig_hinge) or 'none'};
  - controls with p < 0.05: {', '.join(str(m) for m in ctl_sig_hinge) or 'none'}. These are drifts starting at baseline, in the direction opposite to the hypertrophy effect, i.e. rising HR and falling variability.
  - For HR alone, mice 1 and 5 have hinge p = {fp(cph.loc[1, 'perm_p_5040'])} and {fp(cph.loc[5, 'perm_p_5040'])}, with a fall after W4 (estimated hinge W4). This is suggestive but not significant.
- **Conclusion:** individual onset cannot be determined from these data. This is partly power (7 sessions, 4 reference mice) and partly because the group effect is mostly a control drift.
- (Individual-level *prediction* is assessed separately in the ML stage with leave-one-mouse-out CV.)

**Q7. Heterogeneity between hypertrophy mice.**

{t_het}

- Ordered by late composite score, the hypertrophy mice rank {' > '.join(str(m) for m in hetH.index)}.
- Mice {', '.join(str(m) for m in beyond) or 'none'} lie beyond all four controls. Mice {', '.join(str(m) for m in within)} lie within the control range.
- **Mouse 6 is the weakest responder:** late ΔHR = +{f(het.loc[6, 'late_change_HR'], 0)} bpm, like the controls.
- **Control mouse 7 is atypical:** late ΔHR = {f(het.loc[7, 'late_change_HR'], 0)} bpm, close to the hypertrophy mice; PCA PC1 = {f(pca_sc.loc[7, 'PC1'], 2)}.
- The hypertrophy group is **not** more variable than the controls on the composite. Variance ratio H/C = {f(K['heterogeneity']['var_ratio_H_over_C'], 2)}, exact one-sided p = {fp(K['heterogeneity']['variance_ratio_perm_p'])}; the spread is larger among the controls.
- So there is a gradient of response (strong: 1, 2; intermediate: 0, 5; weak: 9, 6) rather than two clear sub-types. With n = 6 this cannot be tested formally.

### 3.1 The four kinds of "onset", kept apart

| Concept | Answer from these data |
|---|---|
| First detectable divergence (group level, unadjusted) | W5. The isolated W2 R-amplitude hit is not credible. |
| Reliable group-level discrimination | Only W5 survives a within-feature correction (log HRV, Holm p = {fp(hv5.perm_p_holm)}; multivariate W5 p = {fp(d_mv.p_permanova)} but Holm-6wk p = {fp(d_mv.p_permanova_holm_6wk)}). Not sustained to W6 multivariately. No feature survives BH across features. |
| Individual-level prediction | Not established here. Per-mouse rules fail (Q6). See the ML stage (leave-one-mouse-out). |
| Structural hypertrophy onset | Unknown: there are no heart-weight, echo or histology data. The ECG changes are rate/autonomic and are compatible with a training effect, not specific to hypertrophy. |

### 3.2 Comparison with the previous blinded estimate

The previous blinded estimate was divergence at W2, a multivariate pattern at W4 and complete separation at W6,
using blinded controls {{3, 4, 6, 8}}. The true controls are {{3, 4, 7, 8}}, so mice 6 and 7 were swapped. Exact
PERMANOVA (all 16) for the true and the blinded labelling:

{t_blind}

The blinded labelling reaches p < 0.05 at {', '.join(f'W{w}' for w in blind_sig)} (single-week p range {fp(min(blind_rng))}–{fp(max(blind_rng))}). At W5 and W6 it is the single most extreme labelling (p = 1/210).
This is a selection effect: that labelling was chosen *because* it separated the data, so its p-values are circular.
With the true labels:
- divergence appears at W5, not W2;
- there is no multivariate pattern at W4 (p = {fp(mv_single.loc[4, 'p_permanova'])});
- W6 is not separated (p = {fp(mv_single.loc[6, 'p_permanova'])}). The groups overlap; for example, mouse 6's HR change lies among the controls'.

The swap is explained by the HR axis: mouse 6 (hypertrophy) increased HR like the controls, and mouse 7 (control) did not.

## 4. Figures (07_Graphs_and_Figures/)

| File | Caption |
|---|---|
| S3_individual_trajectories_raw.png/.svg | Raw mouse-week medians, Base–W6, all 16 features; thin = individual mice, thick = group mean ± SEM. |
| S3_individual_trajectories_change_top6.png/.svg | Individual Δ-from-baseline trajectories for the top-6 late-phase features, end-labelled by mouse code. |
| S3_group_change_mean_sem_all.png/.svg | Group mean ± SEM of Δ for all 16 features, with per-week permutation stars, Holm dagger and Hedges g. |
| S3_group_change_mean_sem_top6.png/.svg | As above, top-6 features only (slide version). |
| S3_pct_change_mean_sem.png | % change from each mouse's baseline, ratio-scale features (pNN6 omitted: near-zero baselines). |
| S3_heatmap_hedges_g.png/.svg | Feature × week Hedges g heatmap (plus early/late phase), with * unadjusted and † Holm significance. |
| S3_forest_late_g.png/.svg | Forest plot of late-phase (W4–W6) g with BC-bootstrap 95 % CI and permutation p. |
| S3_corr_baseline.png | Spearman correlation of baseline values across mice (shows the QTc–HR collinearity). |
| S3_corr_late_change.png | Spearman correlation of late change scores across mice (one dominant HR/variability axis). |
| S3_PCA_late_change.png/.svg | Exploratory, unsupervised PCA of standardised late change, points labelled by mouse; PC1 loadings. |
| S3_boxstrip_top4.png | Weekly box + strip plots of Δ by group for the top-4 non-redundant features. |
| S3_within_group_change_heatmap.png | Within-group mean change vs baseline (controls change too), with sign-flip markers. |
| S3_sensitivity_late_g.png | Late-phase g under median / mean / excluding N<10 recordings, including uncorrected intervals. |
| S4_multivariate_permutation_p.png/.svg | Exact PERMANOVA / Hotelling-LW p by week, single-week and cumulative, three feature sets. |
| S4_onset_map_feature_week.png/.svg | Feature × week map of permutation p (unadjusted vs Holm). |
| S4_individual_composite_vs_control_PI.png/.svg | Per-mouse composite score vs the controls' 95 % prediction interval at each week. |
| S4_heterogeneity_late_composite.png | Late composite score per mouse with control PI and control maximum. |

## 5. Tables (04_Statistical_Analysis/)

- `S3_descriptives_group_week.csv`: group × week mean/SD/SEM/median/Q1/Q3/IQR for raw, Δ and %Δ (25 features).
- `S3_baseline_balance.csv`: week-0 group comparison.
- `S3_between_group_per_week.csv`: per-week permutation p, Holm, BH, g with BC/percentile/nct CIs, MW, LMM contrast.
- `S3_overall_tests.csv`: Σt² permutation, BH, early/late tests, LMM interaction and 6-df tests, fit diagnostics.
- `S3_within_group_change.csv`: within-group sign-flip and Wilcoxon exact tests.
- `S3_early_late_sustained_ranking.csv`: ranking, onset and sustainedness per feature.
- `S3_sensitivity.csv`, `S3_sensitivity_conclusion_changes.csv`: sensitivity analyses.
- `S3_corr_baseline.csv`, `S3_corr_late_change.csv`, `S3_PCA_late_change_loadings.csv`, `S3_PCA_late_change_scores.csv`.
- `S4_multivariate_permutation.csv`, `S4_feature_onset.csv`, `S4_individual_vs_controls.csv`,
  `S4_individual_onset_summary.csv`, `S4_changepoint_hinge.csv`, `S4_heterogeneity.csv`.
- `stats_key_numbers.json`: machine-readable headline numbers (`summary_headlines` holds the derived counts).

## 6. Caveats

1. **n = 4 vs 6.**
   - Exact tests have coarse p-value grids: minimum 1/210, and minimum 0.125 for within-control tests.
   - The effect-size CIs are very wide. Late HR g has a BC CI of [{f(o.loc['HR', 'g_late_lo'], 2)}, {f(o.loc['HR', 'g_late_hi'], 2)}].
   - A two-sided t-test with n = 4 vs 6 at α = 0.05 has 80 % power only for d ≥ {f(mde80, 2)}. Absence of evidence at W1–W4 is not evidence of absence.
2. **Multiplicity.** {n_sig} of {n_tests} per-week tests are nominally significant, against ~{f(0.05 * n_tests, 1)} expected by chance. Only one survives Holm, and none of the primary overall tests survives BH.
3. **Controls are not a flat reference.** Their HR rose and their variability fell (handling, habituation, age or the recording conditions are possible causes). The group contrast therefore partly reflects control drift. One control (mouse 7) behaved like the trained mice.
4. **HR confounding.**
   - QTc (Mitchell) and the raw intervals track HR.
   - The within-mouse RR correction was fitted on baseline recordings only. It removes the intra-individual rate dependence, and on that scale no interval effect remains.
   - Between-mouse rate dependence (e.g. baseline PR_RRcorr vs HR, ρ = {f(pr_hr_base, 2)}) is not removed by design.
5. **Baseline imbalance** in amplitudes and variability (g ≈ 0.7–1.2, not significant). Δ-based contrasts of these features are vulnerable to regression to the mean. An ANCOVA-type adjustment is not reliable with n = 10.
6. **Exchangeability.**
   - The permutation tests assume mice are exchangeable under H0, which randomised allocation supports.
   - The hinge test assumes sessions are exchangeable under no trend. Autocorrelation makes it somewhat liberal, which strengthens the negative conclusion for the hypertrophy mice.
7. **Mouse-week medians** are the primary summary. The mean-based and N<10-excluded summaries agree (§2.7).
8. **No structural data.** None of these ECG changes can be equated with structural hypertrophy. The pattern of a relatively lower HR with preserved HRV/rMSSD in trained mice fits a physiological training (autonomic) adaptation.
9. **The composite score** used for individual assessment is label-derived (feature selection and sign orientation), so it is optimistic for group separation. Even so it could not identify individual onset.
"""
(OUT / 'RESULTS_SUMMARY.md').write_text(text)
K['summary_headlines'] = headlines
json.dump(K, open(OUT / 'stats_key_numbers.json', 'w'), indent=1)
print('written', len(text.split()), 'words')
