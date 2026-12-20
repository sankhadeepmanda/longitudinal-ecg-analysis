# PLAIN-ENGLISH SUMMARY: Endpoint-ECG correlations (exact permutation) and the unified evidence table.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 12 / Phase 6 (exploratory): per-mouse integration of Week-6 endpoints with ECG.

Spearman rho between endpoint (HW/BW, HW/TL, SBP) and ECG features:
  (a) W6 absolute mouse medians (HR, log HRV, log rMSSD, QRS, QT_RRcorr)
  (b) ECG change from baseline (k_delta) at W5 and W6
Inference: EXACT permutation over all 10! = 3,628,800 orderings (pooled), 4! = 24 (Control), 6! = 720 (Exercise).
Group-adjusted association: Pearson r of within-group-centred values, exact stratified permutation (4!*6! = 17,280).
Pooled correlations are confounded by group (group shifts both endpoint and ECG) -> descriptive only.
Also writes the unified evidence table.
"""
import os, json, itertools, math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from stage12_common import *

plt = style()
d = load_endpoint()
isc = d.is_ctrl.values
mw = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'mouse_week_long.csv'))
FEAT = [('HR', 'HR', 'bpm'), ('log_HRV', 'log HRV', 'ln bpm'), ('log_rMSSD', 'log rMSSD', 'ln ms'),
        ('QRS', 'QRS', 'ms'), ('QT_RRcorr', 'QT (RR-corrected)', 'ms')]
ENDP = [('HW_BW_mg_per_g', 'HW/BW', 'mg/g'), ('HW_TL_mg_per_mm', 'HW/TL', 'mg/mm'), ('BP_systolic', 'SBP', 'mmHg')]
for w in [5, 6]:
    sub = mw[mw.week == w].set_index('mouse')
    for f, _, _ in FEAT:
        d[f'W{w}_{f}_delta'] = d.mouse.map(sub[f'{f}_delta'])
        if w == 6:
            d[f'W6_{f}'] = d.mouse.map(sub[f'{f}_median'])

# ------------------------------------------------------------ exact permutation machinery
n = 10
P10 = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(n))), dtype=np.int8,
                  count=math.factorial(n) * n).reshape(-1, n)
PERM = {k: np.array(list(itertools.permutations(range(k))), dtype=np.int8) for k in (4, 6)}


def exact_spearman(x, y, perms):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denom == 0:
        return np.nan, np.nan
    obs = rx @ ry / denom
    null = (ry[perms] @ rx) / denom
    return obs, float(np.mean(np.abs(null) >= abs(obs) - EPS))


ci = np.where(isc)[0]; ei = np.where(~isc)[0]
STRAT = np.array([np.concatenate([ci[pc], ei[pe]]) for pc in PERM[4] for pe in PERM[6]])  # y index perms within group
ORDER = np.concatenate([ci, ei])


def group_adjusted(x, y):
    xc = x.copy(); yc = y.copy()
    for m in (isc, ~isc):
        xc[m] -= xc[m].mean(); yc[m] -= yc[m].mean()
    xo, yo = xc[ORDER], yc  # pair x in ORDER with y permuted within group
    denom = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    obs = (xc * yc).sum() / denom
    null = (yc[STRAT] * xo).sum(1) / denom
    return obs, float(np.mean(np.abs(null) >= abs(obs) - EPS))


rows = []
pairs = []
for e, en, eu in ENDP:
    feats = FEAT if e != 'BP_systolic' else FEAT[:2]
    for f, fn, fu in feats:
        pairs.append(('W6 absolute', e, en, f'W6_{f}', f'W6 {fn}', fu))
for e, en, eu in ENDP:
    for w in [5, 6]:
        for f, fn, fu in FEAT:
            pairs.append((f'W{w} change from baseline', e, en, f'W{w}_{f}_delta', f'Δ{fn} (W{w} − Base)', fu))
for block, e, en, f, fn, fu in pairs:
    x, y = d[e].values.astype(float), d[f].values.astype(float)
    rho, p = exact_spearman(x, y, P10)
    rc, pc = exact_spearman(x[isc], y[isc], PERM[4])
    re_, pe = exact_spearman(x[~isc], y[~isc], PERM[6])
    ra, pa = group_adjusted(x, y)
    rows.append(dict(block=block, endpoint=en, ecg_feature=fn, ecg_column=f, ecg_unit=fu,
                     rho_pooled=rho, p_pooled_exact=p, rho_control=rc, p_control_exact=pc,
                     rho_exercise=re_, p_exercise_exact=pe, r_group_adjusted=ra, p_group_adjusted_exact=pa,
                     n_perm_pooled=len(P10), n_perm_control=24, n_perm_exercise=720, n_perm_adjusted=len(STRAT)))
CR = pd.DataFrame(rows)
CR['q_BH_pooled_all'] = multipletests(CR.p_pooled_exact, method='fdr_bh')[1]
CR['q_BH_group_adjusted_all'] = multipletests(CR.p_group_adjusted_exact, method='fdr_bh')[1]
CR.to_csv(os.path.join(RES, 'endpoint_vs_ECG_correlations.csv'), index=False)
pd.set_option('display.width', 250)
print(CR[['block', 'endpoint', 'ecg_feature', 'rho_pooled', 'p_pooled_exact', 'rho_control', 'rho_exercise', 'p_exercise_exact',
          'r_group_adjusted', 'p_group_adjusted_exact', 'q_BH_pooled_all']].round(3).to_string())
KEYI = dict(n_tests=len(CR), n_pooled_p_lt_05=int((CR.p_pooled_exact < 0.05).sum()),
            n_pooled_q_lt_05=int((CR.q_BH_pooled_all < 0.05).sum()),
            n_adjusted_p_lt_05=int((CR.p_group_adjusted_exact < 0.05).sum()),
            n_adjusted_q_lt_05=int((CR.q_BH_group_adjusted_all < 0.05).sum()),
            n_exercise_p_lt_05=int((CR.p_exercise_exact < 0.05).sum()),
            min_p_control_two_sided=2 / 24, min_p_exercise_two_sided=2 / 720)
# exact minimum attainable two-sided p for the pooled test (perfect monotone association)
KEYI['min_p_pooled_two_sided'] = 2 / math.factorial(10)
print(KEYI)


# ------------------------------------------------------------ scatter grids
def grid(sel, fname, title, rows_e, cols_f):
    nr, nc = len(rows_e), len(cols_f)
    fig, axs = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.25 * nr), dpi=200, squeeze=False)
    for i, (e, en, eu) in enumerate(rows_e):
        for j, (f, fn, fu) in enumerate(cols_f):
            ax = axs[i, j]
            r = sel[(sel.endpoint == en) & (sel.ecg_column == f)]
            if r.empty:
                ax.axis('off'); continue
            r = r.iloc[0]
            for ctrl, c in [(True, C_COL), (False, E_COL)]:
                s = d[d.is_ctrl == ctrl]
                ax.scatter(s[f], s[e], s=34, color=c, edgecolor='white', lw=0.6, zorder=3)
                for xx, yy, mo in zip(s[f], s[e], s.mouse):
                    ax.annotate(str(mo), (xx, yy), xytext=(3, 3), textcoords='offset points', fontsize=6.5, color='#374151')
            ax.set_title(f'ρ = {r.rho_pooled:+.2f} (p = {r.p_pooled_exact:.3f})\n'
                         f'C {r.rho_control:+.2f} | E {r.rho_exercise:+.2f} | adj r {r.r_group_adjusted:+.2f} '
                         f'(p = {r.p_group_adjusted_exact:.2f})', fontsize=7.6)
            if i == nr - 1 or True:
                ax.set_xlabel(f'{fn} ({fu})', fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f'{en} ({eu})', fontsize=9.5)
            ax.tick_params(labelsize=7.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=C_COL, label='Control (sedentary)'),
                        Line2D([], [], marker='o', ls='', color=E_COL, label='Exercise-trained')],
               loc='upper right', ncol=2, fontsize=9, frameon=False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    fig.text(0.01, 0.005, 'EXPLORATORY. ρ = pooled Spearman (exact over 10! orderings) — confounded by group, because group '
             'shifts both variables. C/E = within-group ρ (exact; minimum p 0.083 for n = 4, 0.0028 for n = 6). adj r = Pearson '
             'on within-group-centred values,\nexact stratified permutation (17,280). Labels = coded mouse no. No correction '
             'for multiplicity in panel titles (BH q in endpoint_vs_ECG_correlations.csv).', fontsize=7.6, color=NEU)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    for ext in ['png', 'svg']:
        fig.savefig(os.path.join(FIG, f'{fname}.{ext}'), dpi=200)
    plt.close(fig)


grid(CR[CR.block == 'W6 absolute'], 'S12_endpoint_vs_ECG_scatter',
     'Week-6 endpoints vs Week-6 ECG (per-mouse medians; one dot per mouse)', ENDP,
     [(f'W6_{f}', fn, fu) for f, fn, fu in FEAT])
cols = []
for f, fn, fu in [FEAT[0], FEAT[1], FEAT[2]]:
    for w in [5, 6]:
        cols.append((f'W{w}_{f}_delta', f'Δ{fn} W{w}', fu))
grid(CR[CR.block != 'W6 absolute'], 'S12_endpoint_vs_ECG_delta_scatter',
     'Week-6 endpoints vs ECG change from own baseline at W5 and W6 (one dot per mouse)', ENDP, cols)

# ------------------------------------------------------------ evidence table
K = json.load(open(os.path.join(OUT, 'endpoint_key_numbers.json')))
s3 = pd.read_csv(os.path.join(ROOT, '04_Statistical_Analysis', 'S3_between_group_per_week.csv')).set_index(['feature', 'week'])


def ep(name):
    r = K[name]
    s = (f"{r['mean_ex']:.2f} vs {r['mean_ctrl']:.2f} ({r['pct_diff']:+.1f}% [{r['pct_diff_boot_lo']:+.1f}, {r['pct_diff_boot_hi']:+.1f}]); "
         f"perm p = {r['perm_p']:.4f}")
    if r.get('p_holm_family') not in (None, 'nan') and np.isfinite(float(r['p_holm_family'])):
        s += f" (Holm {float(r['p_holm_family']):.4f})"
    s += f"; g = {r['hedges_g']:.2f} [{r['g_boot_lo']:.2f}, {r['g_boot_hi']:.2f}]"
    return s


def s3txt(f, w):
    r = s3.loc[(f, w)]
    return f"Δ{f} W{w}: g = {r.hedges_g:.2f} [{r.g_boot_lo:.2f}, {r.g_boot_hi:.2f}], perm p = {r.perm_p:.3f} (Holm over weeks {r.perm_p_holm:.3f})"


mc = pd.DataFrame(K['rounding_mc'])
# log-ratio decomposition of the HW/BW group ratio into numerator (HW) and denominator (BW) parts (ratio of group means)
lr_hw = np.log(K['HW']['mean_ex'] / K['HW']['mean_ctrl']); lr_bw = -np.log(K['BW']['mean_ex'] / K['BW']['mean_ctrl'])
share_bw = lr_bw / (lr_hw + lr_bw)
KEYI['HWBW_logratio_share_from_BW'] = float(share_bw)
print('share of HW/BW log-ratio from BW denominator:', share_bw)
mct = mc[(mc.endpoint == 'HW/TL') & mc.scenario.str.startswith('HW jitter')].iloc[0]
wct = mc[(mc.endpoint == 'HW/TL') & mc.scenario.str.startswith('Worst')].iloc[0]
bs = pd.DataFrame(K['BP_sensitivity']).set_index('endpoint')
ev = [
    ('Structural (gravimetric)', 'HW/TL (mg/mm), Week 6, post-mortem',
     ep('HW/TL') + f"; complete separation; rounding MC: p < 0.05 in {100 * mct.frac_perm_p_lt_0_05:.0f}% of draws, "
     f"adversarial worst case {wct.pct_diff_median:+.1f}% (p = {wct.perm_p_median:.3f})",
     'Heart mass relative to skeletal size is higher in exercise-trained mice — consistent with exercise-induced cardiac hypertrophy.',
     'Single endpoint (no baseline HW); HW to 0.01 g (±3.5%); TL ~2% lower in exercised mice (slightly inflates ratio); whole-heart weight '
     'only (no chamber/LV weight, no wet/dry check); cannot show when hypertrophy began.'),
    ('Structural (gravimetric)', 'HW/BW (mg/g), Week 6',
     ep('HW/BW') + '; complete separation; reproduces lab +36.2%',
     'Consistent with increased relative heart mass, but magnified by lower body weight.',
     f"BW is {abs(K['BW']['pct_diff']):.1f}% lower in exercised mice with complete separation (every exercised mouse lighter than every control); "
     f"~{100 * share_bw:.0f}% of the HW/BW log-ratio comes from the lower BW (denominator); ANCOVA cannot separate group from BW."),
    ('Structural (gravimetric)', 'Absolute HW (mg)', ep('HW'),
     'Heart is heavier in absolute terms despite lower BW — supports a true increase in heart mass, not only a denominator effect.',
     'Only 4 distinct HW values (0.13–0.16 g); one tie across groups (C_P_A_4 = P_A_6 = 0.14 g); MWU p limited by ties.'),
    ('Haemodynamic (tail cuff)', 'SBP / DBP / MBP (mmHg, inferred)',
     f"SBP {ep('SBP')}; DBP {K['DBP']['pct_diff']:+.1f}%, MBP {K['MBP']['pct_diff']:+.1f}% (both perm p = {K['DBP']['perm_p']:.4f}, Holm {float(K['DBP']['p_holm_family']):.4f}); "
     f"excluding P_A_3/P_A_5: SBP {bs.loc['SBP', 'pct_diff']:+.1f}%, p = {bs.loc['SBP', 'perm_p']:.3f} (= minimum 2/70), Holm {bs.loc['SBP', 'p_holm_family']:.3f}",
     'Resting BP is higher in the exercised group. This is atypical for purely physiological hypertrophy; it is not evidence of hypertension or of pathological remodelling.',
     'Device, units, measurement date, acclimatisation and time since last exercise bout not stated; per-cycle data absent; restraint/handling stress, '
     'shock-motivated running or recent exercise are possible contributors (untested).'),
    ('Haemodynamic (tail cuff)', 'Cuff pulse rate (bpm, inferred), flow, volume (units not stated)',
     f"Rate {ep('BP cuff rate')}; flow perm p = {K['BP flow']['perm_p']:.3f}; volume perm p = {K['BP volume']['perm_p']:.3f}",
     'No group difference in cuff rate. Cuff rate does not track ECG HR across mice.',
     f"P_A_3 (240 bpm) and P_A_5 (338 bpm) implausible (robust z < −3.5); cuff rate below W6 ECG median HR in "
     f"{K['BP_rate_screen']['n_rate_below_ECG_median']}/10 mice (median {K['BP_rate_screen']['median_rate_minus_ECG']:.0f} bpm): different days/conditions."),
    ('Electrical (ECG, longitudinal)', 'HR / RR, change from baseline (mouse medians)',
     f"{s3txt('HR', 5)}; {s3txt('HR', 6)}",
     'Exercised mice did not show the HR rise seen in controls (control HR +145 bpm by W5, MASTER_FINDINGS.md) — consistent with an exercise/autonomic adaptation.',
     'Group difference only at W5–W6; unadjusted p; largely driven by controls changing; does not by itself indicate structural change.'),
    ('Electrical (ECG, longitudinal)', 'Vagal HRV indices (log HRV, log rMSSD), change from baseline',
     f"{s3txt('log_HRV', 5)}; {s3txt('log_rMSSD', 5)}",
     'Higher vagally-mediated variability in exercised mice at W5 — consistent with training-related autonomic adaptation.',
     'Only log HRV W5 survives Holm across weeks; not sustained at W6 (log HRV W6 g = '
     f"{s3.loc[('log_HRV', 6)].hedges_g:.2f}, p = {s3.loc[('log_HRV', 6)].perm_p:.3f})."),
    ('Electrical (ECG, longitudinal)', 'Conduction / repolarisation (RR-corrected PR, QRS, QT)',
     f"{s3txt('QT_RRcorr', 6)}; {s3txt('QRS_RRcorr', 6)}",
     'No reliable conduction or repolarisation change — compatible with physiological (not pathological) remodelling.',
     'Absence of evidence with n = 10 is not evidence of absence; QTc (Mitchell) tracks HR (rate artefact).'),
    ('Electrical (ECG, ML)', 'Pre-specified LOMO classifier (change features)',
     'Pre-specified earliest-prediction rule not met at any week; best W5 BA 0.79, p = 0.081 (MASTER_FINDINGS.md)',
     'ECG change features do not reliably predict group membership in held-out mice.',
     'n = 10; post-hoc W5 absolute-value models (BA 0.92) need confirmation.'),
    ('Integration (exploratory)', 'Endpoint vs W6 ECG / ΔECG, per mouse (Spearman, exact)',
     f"{KEYI['n_pooled_p_lt_05']}/{KEYI['n_tests']} pooled correlations p < 0.05 ({KEYI['n_pooled_q_lt_05']} with BH q < 0.05); "
     f"{KEYI['n_adjusted_p_lt_05']}/{KEYI['n_tests']} group-adjusted p < 0.05 ({KEYI['n_adjusted_q_lt_05']} with q < 0.05)",
     'Pooled associations mostly reflect the group difference itself; little evidence that, within a group, mice with more heart mass have a different ECG.',
     'Confounded by group; within-group n = 4 and 6; many tests; hypothesis-generating only.'),
    ('Functional (echocardiography)', 'LV mass, wall thickness, EF/FS (planned in mid-sem deck)', 'NOT AVAILABLE — no echo data supplied',
     'Cannot assess chamber dimensions, wall thickness or systolic function.',
     'Planned only; must not be described as performed.'),
    ('Tissue / molecular', 'Histology (H&E, Masson), fibrosis, cardiomyocyte size, fetal-gene markers', 'NOT AVAILABLE — none supplied',
     'Cannot distinguish physiological from pathological hypertrophy at tissue/molecular level.',
     'Planned only (histology shown in mid-sem schematic).'),
]
EV = pd.DataFrame(ev, columns=['Evidence Type', 'Measurement', 'Main Result', 'Biological Interpretation', 'Limitation'])
EV.to_csv(os.path.join(OUT, 'EVIDENCE_TABLE.csv'), index=False)
with open(os.path.join(OUT, 'EVIDENCE_TABLE.md'), 'w') as fh:
    fh.write('# Unified evidence table (Week-6 endpoints + longitudinal ECG)\n\n'
             'Generated by `scripts/stage12_integration.py`. Structural and haemodynamic numbers come from '
             '`Statistical_Results/endpoint_tests_all.csv`; ECG numbers come from `04_Statistical_Analysis/S3_between_group_per_week.csv` '
             '(Δ = change from each mouse\'s own baseline); the ML row is from `MASTER_FINDINGS.md`. % differences are Exercise-trained vs '
             'Control (sedentary) with stratified-bootstrap 95% CI; g = Hedges g [bootstrap 95% CI]; perm p = exact two-sided permutation.\n\n')
    fh.write('| ' + ' | '.join(EV.columns) + ' |\n|' + '---|' * len(EV.columns) + '\n')
    for r in EV.itertuples(index=False):
        fh.write('| ' + ' | '.join(str(v).replace('|', '/') for v in r) + ' |\n')
json.dump(KEYI, open(os.path.join(OUT, 'integration_key_numbers.json'), 'w'), indent=1)
d.to_csv(os.path.join(RES, 'integration_per_mouse.csv'), index=False)
print('done')
