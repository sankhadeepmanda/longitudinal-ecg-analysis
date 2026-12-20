# PLAIN-ENGLISH SUMMARY: ENDPOINT STATISTICS. Group comparison of HW/TL, HW/BW, HW, BW, TL and blood pressure, plus HW-rounding Monte Carlo, body-weight confound and leave-one-out checks.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 12 / Phases 3-5: Week-6 endpoint statistics (HW, BW, TL, HW/BW, HW/TL, BP).

Pre-specified (PROJECT_CONTEXT v2):
  primary  = exact two-sided permutation test of the difference in group means over all C(10,4) = 210 relabellings
  also     = Welch t, exact Mann-Whitney (enumerated, conditional on ties), Hedges g [stratified bootstrap 95% CI
             and noncentral-t CI], mean difference and % difference with stratified-bootstrap 95% CI
  families = structural {HW/TL, HW/BW} Holm; BP {SBP, DBP, MBP} Holm; others supporting (no correction)
Sensitivity: lab fold-change reproduction, HW rounding Monte Carlo, BW confound/ANCOVA, leave-one-out,
BP column checks, BP cuff rate vs ECG HR, exclusion of implausible cuff rates.
Inputs: 11_Experimental_Validation/endpoint_week6_canonical.csv, 03_Cleaned_Data/mouse_week_long.csv,
        03_Cleaned_Data/recordings_clean.csv. Outputs: Statistical_Results/*.csv, *_Analysis.xlsx, S12_* figures.
"""
import os, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from stage12_common import *

plt = style()
d = load_endpoint()
isc = d.is_ctrl.values
KEY = {}

# --------------------------------------------------------------------------- endpoint definitions
EP = [
    ('HW_TL_mg_per_mm', 'HW/TL', 'mg/mm', 'Structural primary (Holm)'),
    ('HW_BW_mg_per_g', 'HW/BW', 'mg/g', 'Structural primary (Holm)'),
    ('HW_mg', 'HW', 'mg', 'Supporting'),
    ('BW_g', 'BW', 'g', 'Supporting'),
    ('TL_mm', 'TL', 'mm', 'Supporting'),
    ('BW_TL_g_per_mm', 'BW/TL', 'g/mm', 'Supporting'),
    ('BP_systolic', 'SBP', 'mmHg (inferred)', 'BP primary (Holm)'),
    ('BP_diastolic', 'DBP', 'mmHg (inferred)', 'BP primary (Holm)'),
    ('BP_mean', 'MBP', 'mmHg (inferred)', 'BP primary (Holm)'),
    ('BP_rate', 'BP cuff rate', 'bpm (inferred)', 'Supporting'),
    ('BP_flow', 'BP flow', 'unit not stated', 'Supporting'),
    ('BP_volume', 'BP volume', 'unit not stated', 'Supporting'),
]
rows = []
for col, name, unit, fam in EP:
    r = full_test(d[col].values, isc, name, unit, fam)
    r['column'] = col
    rows.append(r)
T = pd.DataFrame(rows)
T['p_holm_family'] = np.nan
for fam in ['Structural primary (Holm)', 'BP primary (Holm)']:
    m = T.family == fam
    T.loc[m, 'p_holm_family'] = holm(T.loc[m, 'perm_p'].values)
T.to_csv(os.path.join(RES, 'endpoint_tests_all.csv'), index=False)
print(T[['endpoint', 'mean_ctrl', 'mean_ex', 'pct_diff', 'perm_p', 'p_holm_family', 'welch_p', 'MWU_p_exact',
         'hedges_g', 'g_boot_lo', 'g_boot_hi', 'complete_separation']].to_string())
for _, r in T.iterrows():
    KEY[r.endpoint] = {k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool) else v)
                       for k, v in r.items()}

# minimum attainable p
L = label_matrix(10, 4)
KEY['min_p'] = dict(n_relabellings=len(L), perm_min_two_sided=1 / len(L), mwu_min_two_sided=2 / len(L),
                    holm_2_family_if_both_min=2 / len(L), holm_3_family_if_all_min=3 / len(L))

# descriptives
desc = []
for col, name, unit, fam in EP:
    for g, sub in d.groupby('group_v2'):
        desc.append(dict(endpoint=name, unit=unit, group=g, **describe(sub[col])))
desc = pd.DataFrame(desc)
desc.to_csv(os.path.join(RES, 'endpoint_descriptives.csv'), index=False)

# --------------------------------------------------------------------------- lab fold-change reproduction
fc_rows = []
for col, name in [('HW_BW_mg_per_g', 'HW/BW'), ('HW_TL_mg_per_mm', 'HW/TL'), ('BP_systolic', 'SBP'),
                  ('BP_diastolic', 'DBP'), ('BP_mean', 'MBP')]:
    fc = d[col] / d.loc[isc, col].mean()
    d[f'FC_{col}'] = fc
    fe = fc[~isc]
    fc_rows.append(dict(endpoint=name, ctrl_mean_FC=fc[isc].mean(), ex_mean_FC=fe.mean(), ex_SEM_FC=fe.std(ddof=1) / np.sqrt(6),
                        pct_increase=100 * (fe.mean() - 1), welch_p_on_FC=stats.ttest_ind(fe, fc[isc], equal_var=False).pvalue,
                        perm_p_on_FC=perm_test(fc.values, isc)['perm_p']))
FC = pd.DataFrame(fc_rows)
FC.to_csv(os.path.join(RES, 'lab_foldchange_reproduction.csv'), index=False)
d[['mouse', 'animal_id', 'group_v2'] + [c for c in d.columns if c.startswith('FC_')]].to_csv(
    os.path.join(RES, 'foldchange_per_mouse.csv'), index=False)
print(FC.to_string())
KEY['foldchange'] = FC.set_index('endpoint').to_dict('index')

# --------------------------------------------------------------------------- recording resolution
def resolution(v):
    for r in [1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001]:  # largest step of which every value is a multiple
        if np.allclose(np.round(np.asarray(v) / r) * r, v, atol=1e-9):
            return r
    return np.nan
RESN = {c: resolution(d[c]) for c in ['HW_g', 'BW_g', 'TL_mm']}
KEY['recording_resolution'] = RESN
KEY['HW_distinct_g'] = sorted(d.HW_g.unique().tolist())
print('resolution', RESN)

# --------------------------------------------------------------------------- rounding Monte Carlo
W = diff_weights(L)
N_MC = 20000
rng = np.random.default_rng(SEED + 1)

def mc_stats(HWmg, BW, TL):
    out = {}
    for nm, X in [('HW/BW', HWmg / BW), ('HW/TL', HWmg / TL)]:
        Tall = X @ W
        Tobs = X[:, ~isc].mean(1) - X[:, isc].mean(1)
        p = np.mean(np.abs(Tall) >= np.abs(Tobs)[:, None] - EPS, axis=1)
        mc_, me_ = X[:, isc].mean(1), X[:, ~isc].mean(1)
        vc, ve = X[:, isc].var(1, ddof=1), X[:, ~isc].var(1, ddof=1)
        sp = np.sqrt((3 * vc + 5 * ve) / 8)
        g = (me_ - mc_) / sp * (1 - 3 / (4 * 10 - 9))
        sep = X[:, ~isc].min(1) > X[:, isc].max(1)
        out[nm] = pd.DataFrame(dict(pct_diff=100 * (me_ / mc_ - 1), mean_diff=me_ - mc_, g=g, perm_p=p, complete_sep=sep))
    return out

HW0, BW0, TL0 = d.HW_mg.values, d.BW_g.values, d.TL_mm.values
scen = {}
U = rng.uniform(-5, 5, (N_MC, 10))  # +/-0.005 g = +/-5 mg
scen['HW jitter only (±0.005 g)'] = mc_stats(HW0 + U, np.tile(BW0, (N_MC, 1)), np.tile(TL0, (N_MC, 1)))
hb, ht = RESN['BW_g'] / 2, RESN['TL_mm'] / 2
scen[f'HW ±0.005 g + BW ±{hb:g} g + TL ±{ht:g} mm'] = mc_stats(
    HW0 + U, BW0 + rng.uniform(-hb, hb, (N_MC, 10)), TL0 + rng.uniform(-ht, ht, (N_MC, 10)))
# adversarial worst case: controls +5 mg, exercise -5 mg
wc = HW0 + np.where(isc, 5, -5)
scen['Worst case (ctrl +0.005 g, ex −0.005 g)'] = mc_stats(wc[None, :], BW0[None, :], TL0[None, :])
mc_rows = []
for sname, res in scen.items():
    for nm, df in res.items():
        q = lambda c, a: float(np.percentile(df[c], a))
        mc_rows.append(dict(scenario=sname, endpoint=nm, n_draws=len(df),
                            pct_diff_median=q('pct_diff', 50), pct_diff_p2_5=q('pct_diff', 2.5), pct_diff_p97_5=q('pct_diff', 97.5),
                            pct_diff_min=df.pct_diff.min(), pct_diff_max=df.pct_diff.max(),
                            g_median=q('g', 50), g_p2_5=q('g', 2.5), g_p97_5=q('g', 97.5),
                            perm_p_median=q('perm_p', 50), perm_p_p97_5=q('perm_p', 97.5), perm_p_max=df.perm_p.max(),
                            frac_perm_p_lt_0_05=float((df.perm_p < 0.05).mean()),
                            frac_perm_p_eq_min=float((df.perm_p <= 1 / 210 + EPS).mean()),
                            frac_complete_separation=float(df.complete_sep.mean())))
MC = pd.DataFrame(mc_rows)
MC.to_csv(os.path.join(RES, 'HW_rounding_montecarlo_summary.csv'), index=False)
for nm in ['HW/BW', 'HW/TL']:
    scen['HW jitter only (±0.005 g)'][nm].to_csv(os.path.join(RES, f'HW_rounding_montecarlo_draws_{nm.replace("/", "_")}.csv'), index=False)
print(MC.to_string())
KEY['rounding_mc'] = MC.to_dict('records')

# --------------------------------------------------------------------------- leave-one-out
loo = []
for col, nm in [('HW_TL_mg_per_mm', 'HW/TL'), ('HW_BW_mg_per_g', 'HW/BW'), ('HW_mg', 'HW')]:
    for i in range(10):
        keep = np.arange(10) != i
        x, c = d[col].values[keep], isc[keep]
        pt = perm_test(x, c)
        loo.append(dict(endpoint=nm, dropped_mouse=int(d.mouse[i]), dropped_animal=d.animal_id[i], dropped_group=d.group_v2[i],
                        n_ctrl=int(c.sum()), n_ex=int((~c).sum()), mean_ctrl=x[c].mean(), mean_ex=x[~c].mean(),
                        pct_diff=100 * (x[~c].mean() / x[c].mean() - 1), hedges_g=hedges_g(x[~c], x[c]),
                        perm_p=pt['perm_p'], perm_min_p=pt['perm_min_p'], n_relabellings=pt['perm_n'],
                        complete_separation=bool(x[~c].min() > x[c].max())))
LOO = pd.DataFrame(loo)
LOO.to_csv(os.path.join(RES, 'leave_one_out_HW.csv'), index=False)
KEY['LOO'] = {nm: dict(pct_min=g.pct_diff.min(), pct_max=g.pct_diff.max(), g_min=g.hedges_g.min(), g_max=g.hedges_g.max(),
                       p_max=g.perm_p.max(), all_sep=bool(g.complete_separation.all()))
              for nm, g in LOO.groupby('endpoint')}
print(LOO.groupby('endpoint')[['pct_diff', 'hedges_g', 'perm_p']].agg(['min', 'max']))

# --------------------------------------------------------------------------- BW confound
bwc, bwe = d.BW_g[isc], d.BW_g[~isc]
conf = dict(max_BW_ex=bwe.max(), min_BW_ctrl=bwc.min(), complete_separation_BW=bool(bwe.max() < bwc.min()),
            n_pairs_ex_lt_ctrl=int(sum(a < b for a in bwe for b in bwc)), n_pairs=24,
            every_ex_below_every_ctrl=bool(all(a < b for a in bwe for b in bwc)))
d['grp'] = (~isc).astype(int)
r_pb = stats.pearsonr(d.grp, d.BW_g)
conf['pointbiserial_r_group_BW'] = r_pb.statistic
conf['VIF_group_BW'] = 1 / (1 - r_pb.statistic ** 2)
anc_rows = []
for form in ['HW_mg ~ grp', 'HW_mg ~ grp + BW_g', 'HW_mg ~ BW_g', 'HW_mg ~ grp + TL_mm']:
    f = smf.ols(form, d).fit()
    for term in f.params.index:
        anc_rows.append(dict(model=form, term=term, estimate=f.params[term], SE=f.bse[term],
                             ci_lo=f.conf_int().loc[term, 0], ci_hi=f.conf_int().loc[term, 1], p=f.pvalues[term],
                             R2=f.rsquared, cond_number=f.condition_number))
ANC = pd.DataFrame(anc_rows)
ANC.to_csv(os.path.join(RES, 'BW_confound_ANCOVA.csv'), index=False)
r_tl = stats.pearsonr(d.grp, d.TL_mm)
conf['pointbiserial_r_group_TL'] = r_tl.statistic
conf['VIF_group_TL'] = 1 / (1 - r_tl.statistic ** 2)
conf['TL_overlap'] = bool(d.TL_mm[~isc].max() >= d.TL_mm[isc].min())
# within-group associations (descriptive only)
for g, sub in d.groupby('group_v2'):
    conf[f'spearman_HW_BW_within_{g}'] = stats.spearmanr(sub.HW_mg, sub.BW_g).statistic
    conf[f'HW_distinct_within_{g}'] = int(sub.HW_mg.nunique())
KEY['BW_confound'] = conf
pd.DataFrame([conf]).T.rename(columns={0: 'value'}).to_csv(os.path.join(RES, 'BW_confound_summary.csv'))
print(conf); print(ANC.to_string())

# --------------------------------------------------------------------------- BP column verification
bp = d[['mouse', 'animal_id', 'group_v2', 'BP_systolic', 'BP_diastolic', 'BP_mean', 'BP_rate', 'BP_flow', 'BP_volume']].copy()
bp['pulse_pressure'] = bp.BP_systolic - bp.BP_diastolic
bp['MAP_formula_DBP_plus_PP_over_3'] = bp.BP_diastolic + bp.pulse_pressure / 3
bp['Mean_minus_formula'] = bp.BP_mean - bp.MAP_formula_DBP_plus_PP_over_3

def implied_n(vals, nmax=200, tol=1e-6):
    for n in range(1, nmax + 1):
        if all(abs(v * n - round(v * n)) < tol * max(1, abs(v * n)) for v in vals):
            return n
    return np.nan
bp['implied_cycles_SBP_DBP_rate'] = [implied_n([a, b, c]) for a, b, c in zip(bp.BP_systolic, bp.BP_diastolic, bp.BP_rate)]
bp['implied_cycles_Mean'] = [implied_n([v]) for v in bp.BP_mean]
bp['implied_cycles_min_consistent'] = [int(np.lcm(int(a), int(b))) for a, b in zip(bp.implied_cycles_SBP_DBP_rate, bp.implied_cycles_Mean)]
bp['implied_cycles_Flow_x100'] = [implied_n([v * 100]) for v in bp.BP_flow]
bp['Volume_over_Flow'] = bp.BP_volume / bp.BP_flow
KEY['BP_checks'] = dict(Mean_minus_formula_min=bp.Mean_minus_formula.min(), Mean_minus_formula_max=bp.Mean_minus_formula.max(),
                        Mean_between_DBP_SBP=bool(((bp.BP_mean > bp.BP_diastolic) & (bp.BP_mean < bp.BP_systolic)).all()),
                        implied_cycles=bp.implied_cycles_SBP_DBP_rate.tolist(),
                        implied_cycles_min_consistent=dict(zip(bp.animal_id, bp.implied_cycles_min_consistent)),
                        spearman_flow_volume=stats.spearmanr(bp.BP_flow, bp.BP_volume).statistic)

# --------------------------------------------------------------------------- BP rate vs ECG HR
mw = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'mouse_week_long.csv'))
w6 = mw[mw.week == 6].set_index('mouse')
rc = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'recordings_clean.csv'))
rc6 = rc[rc.week == 6].groupby('mouse').HR.agg(['min', 'max', 'count'])
bp['ECG_W6_HR_median'] = bp.mouse.map(w6.HR_median)
bp['ECG_W6_HR_IQR'] = bp.mouse.map(w6.HR_IQR)
bp['ECG_W6_HR_min_segment'] = bp.mouse.map(rc6['min'])
bp['ECG_W6_HR_max_segment'] = bp.mouse.map(rc6['max'])
bp['ECG_W6_n_segments'] = bp.mouse.map(rc6['count'])
bp['rate_minus_ECG_HR'] = bp.BP_rate - bp.ECG_W6_HR_median
bp['rate_over_ECG_HR'] = bp.BP_rate / bp.ECG_W6_HR_median
bp['rate_below_all_W6_ECG_segments'] = bp.BP_rate < bp.ECG_W6_HR_min_segment
FLAG = ['P_A_3', 'P_A_5']
# robust outlier screen of cuff rate across all 10 mice (median / MAD, scaled MAD)
med_r = bp.BP_rate.median(); mad_r = 1.4826 * np.median(np.abs(bp.BP_rate - med_r))
bp['rate_robust_z'] = (bp.BP_rate - med_r) / mad_r
KEY['BP_rate_screen'] = dict(median=med_r, scaled_MAD=mad_r, others_min=bp.BP_rate[~bp.animal_id.isin(FLAG)].min(),
                             others_max=bp.BP_rate[~bp.animal_id.isin(FLAG)].max(),
                             n_rate_below_all_W6_ECG_segments=int(bp.rate_below_all_W6_ECG_segments.sum()),
                             n_rate_below_ECG_median=int((bp.rate_minus_ECG_HR < 0).sum()),
                             median_rate_minus_ECG=float(bp.rate_minus_ECG_HR.median()),
                             robust_z={a: float(z) for a, z in zip(bp.animal_id, bp.rate_robust_z)})
print(KEY['BP_rate_screen'])
bp['flag_implausible_cuff_rate'] = bp.animal_id.isin(FLAG)
bp.to_csv(os.path.join(RES, 'BP_column_checks_and_rate_vs_ECG.csv'), index=False)
rho_all = stats.spearmanr(bp.BP_rate, bp.ECG_W6_HR_median)
nf = ~bp.flag_implausible_cuff_rate
rho_nf = stats.spearmanr(bp.BP_rate[nf], bp.ECG_W6_HR_median[nf])
KEY['BP_rate_vs_ECG'] = dict(spearman_all=rho_all.statistic, spearman_all_p=rho_all.pvalue,
                             spearman_excl_flagged=rho_nf.statistic, spearman_excl_flagged_p=rho_nf.pvalue,
                             per_mouse=bp[['animal_id', 'mouse', 'BP_rate', 'ECG_W6_HR_median', 'ECG_W6_HR_min_segment',
                                           'rate_minus_ECG_HR', 'rate_below_all_W6_ECG_segments']].to_dict('records'))
print(bp[['animal_id', 'BP_rate', 'ECG_W6_HR_median', 'ECG_W6_HR_min_segment', 'rate_minus_ECG_HR', 'Mean_minus_formula',
          'implied_cycles_SBP_DBP_rate']].to_string())

# --------------------------------------------------------------------------- BP sensitivity
sens = []
keep = ~d.animal_id.isin(FLAG).values
for col, nm in [('BP_rate', 'BP cuff rate'), ('BP_systolic', 'SBP'), ('BP_diastolic', 'DBP'), ('BP_mean', 'MBP'),
                ('BP_flow', 'BP flow'), ('BP_volume', 'BP volume')]:
    r = full_test(d[col].values[keep], isc[keep], nm)
    r['analysis'] = 'exclude P_A_3 and P_A_5 (implausible cuff rate) -> 4 ctrl vs 4 ex, C(8,4)=70 relabellings'
    sens.append(r)
S = pd.DataFrame(sens)
m = S.endpoint.isin(['SBP', 'DBP', 'MBP'])
S.loc[m, 'p_holm_family'] = holm(S.loc[m, 'perm_p'].values)
# replace rate of flagged mice by their ECG HR (alternative sensitivity, rate only)
alt = d.BP_rate.values.copy()
alt[~keep] = d.mouse[~keep].map(w6.HR_median).values
r = full_test(alt, isc, 'BP cuff rate (flagged replaced by W6 ECG HR median)')
r['analysis'] = 'replace flagged cuff rates with W6 ECG HR median (n = 4 vs 6)'
S = pd.concat([S, pd.DataFrame([r])], ignore_index=True)
S.to_csv(os.path.join(RES, 'BP_sensitivity.csv'), index=False)
print(S[['endpoint', 'n_ctrl', 'n_ex', 'pct_diff', 'perm_p', 'perm_min_p', 'p_holm_family', 'hedges_g']].to_string())
KEY['BP_sensitivity'] = S[['endpoint', 'analysis', 'n_ctrl', 'n_ex', 'mean_ctrl', 'mean_ex', 'pct_diff', 'perm_p', 'perm_min_p',
                           'p_holm_family', 'welch_p', 'hedges_g', 'g_boot_lo', 'g_boot_hi']].to_dict('records')

# --------------------------------------------------------------------------- figures
codes = {r.mouse: r.animal_id for r in d.itertuples()}

def repel(y, gap):
    """Return label y-positions (same order as y) with at least `gap` separation, staying close to y."""
    y = np.asarray(y, float); o = np.argsort(y); pos = y[o].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(pos); out[o] = pos
    return out


def strip(ax, col, ylabel, res, title=None, labels=True, ylim=None, show_holm=True, flag=None, fs_lab=7.5):
    allv = d[col].values
    rng_all = (allv.max() - allv.min()) or 1
    if ylim:
        ax.set_ylim(*ylim)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for gi, (ctrl, colr, xl) in enumerate([(True, C_COL, 0), (False, E_COL, 1)]):
        sub = d[d.is_ctrl == ctrl]
        v = sub[col].values
        xs = spread_x(v, xl, width=0.13, tol=span * 0.022)
        m, s = v.mean(), v.std(ddof=1)
        ax.hlines(m, xl - 0.27, xl + 0.27, color=colr, lw=2.6, zorder=2)
        ax.errorbar(xl - 0.32, m, yerr=s, color='black', capsize=5, lw=1.3, capthick=1.3, zorder=3)
        ly = repel(v, span * 0.045)
        for xx, vv, yy, mo, an in zip(xs, v, ly, sub.mouse, sub.animal_id):
            fl = flag is not None and an in flag
            ax.scatter(xx, vv, s=50, color=EMPH if fl else colr, edgecolor='white', lw=0.8, zorder=4,
                       marker='D' if fl else 'o')
            if labels:
                lx = xl + 0.3
                ax.plot([xx + 0.03, lx - 0.02], [vv, yy], color='#9CA3AF', lw=0.5, zorder=1)
                ax.text(lx, yy, str(mo), fontsize=fs_lab, va='center', ha='left', color='#374151', zorder=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Control\n(sedentary)', 'Exercise-\ntrained'])
    ax.set_xlim(-0.6, 1.55)
    ax.set_ylabel(ylabel)
    if title: ax.set_title(title, fontsize=12, fontweight='bold')
    if res is not None:
        txt = f"perm p = {res['perm_p']:.4f}"
        if show_holm and np.isfinite(res.get('p_holm_family', np.nan)):
            txt += f" (Holm {res['p_holm_family']:.4f})"
        txt += f"\ng = {res['hedges_g']:.2f} [{res['g_boot_lo']:.2f}, {res['g_boot_hi']:.2f}]"
        txt += f"\nΔ = {res['pct_diff']:+.1f}% [{res['pct_diff_boot_lo']:+.1f}, {res['pct_diff_boot_hi']:+.1f}]"
        ax.text(0.5, 1.0, txt, transform=ax.transAxes, ha='center', va='bottom', fontsize=8.2, color='#111827')

Tr = T.set_index('endpoint')
# ---- HW panel (5 panels)
fig, axs = plt.subplots(1, 5, figsize=(17, 5.6), dpi=200)
spec = [('HW_BW_mg_per_g', 'HW/BW (mg/g)', 'HW/BW'), ('HW_TL_mg_per_mm', 'HW/TL (mg/mm)', 'HW/TL'),
        ('HW_mg', 'Heart weight, HW (mg)', 'HW'), ('BW_g', 'Body weight, BW (g)', 'BW'), ('TL_mm', 'Tibia length, TL (mm)', 'TL')]
for ax, (col, yl, nm) in zip(axs, spec):
    v = d[col]; pad = (v.max() - v.min()) * 0.35
    strip(ax, col, yl, Tr.loc[nm].to_dict() | {'p_holm_family': Tr.loc[nm, 'p_holm_family']}, ylim=(v.min() - pad, v.max() + pad))
    ax.set_title(nm + (' (primary)' if 'primary' in Tr.loc[nm, 'family'] else ' (supporting)'), fontsize=11.5,
                 fontweight='bold', pad=50)
fig.suptitle('Week-6 gravimetric endpoints (one dot per mouse; labels = coded mouse no.; line = mean, whisker = ±SD)',
             x=0.01, ha='left', fontsize=13, fontweight='bold')
fig.text(0.01, 0.01, 'p = exact two-sided permutation (210 relabellings; min attainable 0.0048); Holm within {HW/TL, HW/BW}. '
         'g = Hedges g [stratified bootstrap 95% CI]; Δ = % difference Exercise vs Control [bootstrap 95% CI]. '
         'HW recorded to 0.01 g (4 distinct values); BW/HW units inferred (g).', fontsize=8, color=NEU)
fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.14, wspace=0.42)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_endpoint_HW_panel.{ext}'), dpi=200)
plt.close(fig)

# ---- hero 2-panel
fig, axs = plt.subplots(1, 2, figsize=(10, 5.8), dpi=200)
for ax, (col, yl, nm) in zip(axs, spec[:2]):
    v = d[col]; pad = (v.max() - v.min()) * 0.3
    strip(ax, col, yl, None, ylim=(v.min() - pad, v.max() + pad * 0.9), fs_lab=8.5)
    r = Tr.loc[nm]
    ax.set_title(f"{nm}: {r.pct_diff:+.1f}% [{r.pct_diff_boot_lo:+.1f}, {r.pct_diff_boot_hi:+.1f}]",
                 fontsize=13, fontweight='bold', pad=46)
    ax.text(0.5, 1.0, f"exact permutation p = {r.perm_p:.4f} (Holm {r.p_holm_family:.4f})\n"
                      f"Hedges g = {r.hedges_g:.2f} [{r.g_boot_lo:.2f}, {r.g_boot_hi:.2f}]; no overlap between groups",
            transform=ax.transAxes, ha='center', va='bottom', fontsize=9.2)
fig.suptitle('Confirming hypertrophy: relative heart mass at Week 6 (n = 4 vs 6 mice)', x=0.01, ha='left',
             fontsize=14, fontweight='bold')
fig.text(0.01, 0.012, 'Each dot = one mouse (label = coded no.). Horizontal line = group mean, black whisker = ±SD. p = 1/210 is the smallest '
         'value attainable with 4 vs 6 mice.\nHW/BW partly reflects the lower BW of exercised mice; HW/TL (tibia-length '
         'normalised) is the more robust index. HW resolution 0.01 g.', fontsize=8.2, color=NEU)
fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.17, wspace=0.35)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_endpoint_HW_hero.{ext}'), dpi=200)
plt.close(fig)

# ---- BP panel
fig, axs = plt.subplots(2, 3, figsize=(14, 10), dpi=200)
bspec = [('BP_systolic', 'Systolic BP (mmHg, inferred)', 'SBP'), ('BP_diastolic', 'Diastolic BP (mmHg, inferred)', 'DBP'),
         ('BP_mean', 'Mean BP (mmHg, inferred)', 'MBP'), ('BP_rate', 'Cuff pulse rate (bpm, inferred)', 'BP cuff rate'),
         ('BP_flow', 'Flow (unit not stated)', 'BP flow'), ('BP_volume', 'Volume (unit not stated)', 'BP volume')]
for ax, (col, yl, nm) in zip(axs.ravel(), bspec):
    v = d[col]; pad = (v.max() - v.min()) * 0.3
    strip(ax, col, yl, Tr.loc[nm].to_dict() | {'p_holm_family': Tr.loc[nm, 'p_holm_family']},
          ylim=(v.min() - pad, v.max() + pad), flag=FLAG)
    ax.set_title(nm + (' (primary)' if 'primary' in Tr.loc[nm, 'family'] else ' (supporting)'), fontsize=11.5,
                 fontweight='bold', pad=48)
axs[1, 0].text(0.02, 0.02, '◆ = flagged cuff rate (P_A_3 = 1, P_A_5 = 0)', transform=axs[1, 0].transAxes, fontsize=8, color=EMPH)
fig.suptitle('Week-6 tail-cuff blood pressure (device and units not stated in source; one dot per mouse)',
             x=0.01, ha='left', fontsize=13, fontweight='bold')
fig.text(0.01, 0.008, 'p = exact permutation (210 relabellings); Holm within {SBP, DBP, MBP}. Values are per-mouse averages of '
         'several cuff cycles (per-cycle data not supplied). Higher BP in exercised mice is atypical for purely physiological '
         'hypertrophy\nand is reported as a caveat (possible contributors: restraint/handling stress, shock-motivated running, '
         'unknown time since last bout); it is not a diagnosis of hypertension.', fontsize=8, color=NEU)
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.1, wspace=0.4, hspace=0.62)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_BP_panel.{ext}'), dpi=200)
plt.close(fig)

# ---- BP rate vs ECG HR
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), dpi=200, gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]
lo, hi = 200, 760
ax.plot([lo, hi], [lo, hi], color=NEU, ls='--', lw=1, label='identity (cuff = ECG)')
for r in bp.itertuples():
    c = C_COL if r.group_v2.startswith('Control') else E_COL
    fl = r.flag_implausible_cuff_rate
    ax.errorbar(r.ECG_W6_HR_median, r.BP_rate, xerr=[[r.ECG_W6_HR_median - r.ECG_W6_HR_min_segment],
                                                    [r.ECG_W6_HR_max_segment - r.ECG_W6_HR_median]],
                fmt='D' if fl else 'o', color=EMPH if fl else c, ms=7, mec='white', elinewidth=0.8, alpha=0.9, zorder=3)
    off = {7: (-30, 52), 4: (25, 34), 8: (8, -16), 6: (-62, -20), 3: (8, -14), 9: (-40, 10), 5: (-20, 10), 2: (4, 9),
           0: (6, 8), 1: (6, 8)}[r.mouse]
    ax.annotate(f'{r.animal_id} ({r.mouse})', (r.ECG_W6_HR_median, r.BP_rate), xytext=off, textcoords='offset points',
                fontsize=7.5, arrowprops=dict(arrowstyle='-', color='#9CA3AF', lw=0.5, shrinkA=0, shrinkB=3))
hi = 840
ax.set_xlim(lo, hi); ax.set_ylim(lo, 760)
ax.set_xlabel('W6 ECG heart rate, median of segments (bpm)\nwhisker = range of W6 ECG segments')
ax.set_ylabel('BP-cuff pulse rate (bpm, inferred)')
ax.set_title(f'A  Cuff rate vs ECG HR (Spearman ρ = {rho_all.statistic:.2f}; '
             f'excl. flagged {rho_nf.statistic:.2f})', loc='left', fontsize=11)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=NEU, ls='--', label='identity'),
                   Line2D([], [], marker='o', ls='', color=C_COL, label='Control (sedentary)'),
                   Line2D([], [], marker='o', ls='', color=E_COL, label='Exercise-trained'),
                   Line2D([], [], marker='D', ls='', color=EMPH, label='flagged cuff rate')],
          loc='upper left', fontsize=8, frameon=False)
ax = axs[1]
bb = bp.sort_values(['group_v2', 'mouse']).reset_index(drop=True)
y = np.arange(len(bb))
for i, r in bb.iterrows():
    c = C_COL if r.group_v2.startswith('Control') else E_COL
    ax.plot([r.ECG_W6_HR_median, r.BP_rate], [i, i], color=NEU, lw=1.2, zorder=1)
    ax.scatter(r.ECG_W6_HR_median, i, s=60, color=c, zorder=3, marker='o')
    ax.scatter(r.BP_rate, i, s=60, color=EMPH if r.flag_implausible_cuff_rate else 'white', edgecolor=c, lw=1.8, zorder=3,
               marker='D' if r.flag_implausible_cuff_rate else 's')
    ax.text(865, i, f'{r.rate_minus_ECG_HR:+.0f}', va='center', ha='right', fontsize=8.5,
            color=EMPH if r.flag_implausible_cuff_rate else 'black')
ax.set_yticks(y); ax.set_yticklabels([f'{a} ({m})' for a, m in zip(bb.animal_id, bb.mouse)])
ax.set_xlim(200, 870)
ax.axvspan(812, 870, color='#F3F4F6', zorder=0)
ax.text(865, len(bb) - 0.45, 'cuff − ECG\n(bpm)', fontsize=8, va='bottom', ha='right')
ax.set_xlabel('Heart rate (bpm)')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=NEU, label='W6 ECG HR (median)'),
                   Line2D([], [], marker='s', ls='', mfc='white', mec=NEU, mew=1.8, label='BP-cuff rate'),
                   Line2D([], [], marker='D', ls='', color=EMPH, label='flagged cuff rate')],
          loc='lower left', fontsize=8, frameon=True, framealpha=0.95, edgecolor='none')
ax.set_title('B  Per-mouse comparison', loc='left', fontsize=11)
fig.text(0.01, 0.01, 'ECG W6 sessions were recorded 17–18 Oct 2026; the BP measurement date and conditions are not stated, so the '
         'two measurements are not simultaneous and cuff rate is lower than ECG HR in most mice (both groups).\nP_A_3 (240 bpm) '
         'and P_A_5 (338 bpm) are flagged because they lie far below every other cuff reading (426–538 bpm; robust z < −3.5) '
         '— probable cuff-rate artefacts, not physiology.', fontsize=8, color=NEU)
fig.subplots_adjust(left=0.07, right=0.97, top=0.9, bottom=0.2, wspace=0.32)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_BP_rate_vs_ECG_HR.{ext}'), dpi=200)
plt.close(fig)

# ---- rounding sensitivity
fig, axs = plt.subplots(2, 2, figsize=(12, 8), dpi=200)
draws = scen['HW jitter only (±0.005 g)']
wcs = scen['Worst case (ctrl +0.005 g, ex −0.005 g)']
for j, nm in enumerate(['HW/BW', 'HW/TL']):
    df = draws[nm]
    ax = axs[0, j]
    ax.hist(df.pct_diff, bins=60, color=E_COL, alpha=0.75)
    ax.axvline(Tr.loc[nm, 'pct_diff'], color='black', lw=1.5, label=f'recorded values: {Tr.loc[nm, "pct_diff"]:+.1f}%')
    ax.axvline(wcs[nm].pct_diff.iloc[0], color=EMPH, lw=1.5, ls='--', label=f'adversarial worst case: {wcs[nm].pct_diff.iloc[0]:+.1f}%')
    ax.axvline(0, color=NEU, lw=0.8)
    ax.set_xlabel('% difference, Exercise vs Control'); ax.set_ylabel('Monte-Carlo draws')
    ax.set_title(f'{nm}: % difference under ±0.005 g HW jitter', fontsize=11.5, loc='left')
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.set_xlim(min(-2, df.pct_diff.min() - 2), df.pct_diff.max() + 4)
    ax = axs[1, j]
    vals, cnts = np.unique(np.round(df.perm_p * 210).astype(int), return_counts=True)
    ax.bar(vals / 210, cnts / len(df) * 100, width=0.6 / 210 * 1.0 + 0.0015, color=E_COL, alpha=0.8)
    ax.axvline(0.05, color=EMPH, ls='--', lw=1)
    ax.set_xlabel('Exact permutation p (210 relabellings)'); ax.set_ylabel('% of draws')
    ax.set_xlim(0, 0.06)
    fr = (df.perm_p < 0.05).mean() * 100; fm = (df.perm_p <= 1 / 210 + EPS).mean() * 100
    ax.set_title(f'{nm}: p < 0.05 in {fr:.1f}% of draws; p = 1/210 in {fm:.1f}%', fontsize=11.5, loc='left')
    ax.text(0.051, ax.get_ylim()[1] * 0.9, 'α = 0.05', color=EMPH, fontsize=8)
fig.suptitle(f'HW rounding sensitivity: each HW + Uniform(−0.005, +0.005) g, {N_MC:,} Monte-Carlo draws (BW, TL fixed)',
             x=0.01, ha='left', fontsize=13, fontweight='bold')
fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.08, hspace=0.42, wspace=0.25)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_rounding_sensitivity.{ext}'), dpi=200)
plt.close(fig)

# --------------------------------------------------------------------------- workbooks
def tests_table(names):
    cols = ['endpoint', 'unit', 'family', 'n_ctrl', 'n_ex', 'mean_ctrl', 'SD_ctrl', 'mean_ex', 'SD_ex', 'mean_diff',
            'mean_diff_boot_lo', 'mean_diff_boot_hi', 'welch_diff_lo', 'welch_diff_hi', 'pct_diff', 'pct_diff_boot_lo',
            'pct_diff_boot_hi', 'perm_p', 'perm_n', 'perm_min_p', 'p_holm_family', 'welch_t', 'welch_df', 'welch_p',
            'MWU_U_exercise', 'MWU_p_exact', 'MWU_ties', 'hedges_g', 'g_boot_lo', 'g_boot_hi', 'g_nct_lo', 'g_nct_hi',
            'g_boot_n_degenerate', 'complete_separation', 'n_pairs_ex_gt_ctrl', 'n_pairs_tied']
    t = T[T.endpoint.isin(names)][cols].copy()
    return t

notes_common = ['Effect = Exercise-trained minus Control (sedentary). perm_p = exact two-sided permutation over all 210 '
                'relabellings (primary; minimum attainable 1/210 = 0.0048). MWU_p_exact = enumerated, conditional on ties '
                '(minimum 2/210 = 0.0095). CIs: stratified bootstrap (10,000 resamples within group, percentile).']
indiv_cols = ['mouse', 'animal_id', 'group_v2', 'source_id_HW', 'HW_sheet_row', 'BW_g', 'HW_g', 'HW_mg', 'TL_mm',
              'HW_BW_mg_per_g', 'HW_TL_mg_per_mm', 'BW_TL_g_per_mm']
ren = {'mouse': 'Coded mouse no.', 'animal_id': 'Animal ID', 'group_v2': 'Group', 'BW_g': 'BW (g, inferred unit)',
       'HW_g': 'HW (g, inferred unit; 0.01 g resolution)', 'HW_mg': 'HW (mg)', 'TL_mm': 'TL (mm)',
       'HW_BW_mg_per_g': 'HW/BW (mg/g)', 'HW_TL_mg_per_mm': 'HW/TL (mg/mm)', 'BW_TL_g_per_mm': 'BW/TL (g/mm)'}
for key, nm, fccol in [('HW_BW', 'HW/BW', 'FC_HW_BW_mg_per_g'), ('HW_TL', 'HW/TL', 'FC_HW_TL_mg_per_mm')]:
    ind = d[indiv_cols + [fccol]].rename(columns=ren | {fccol: f'{nm} fold change (mean of Control = 1)'})
    sheets = {
        'Individual_Values': ind,
        'Group_Descriptives': desc[desc.endpoint.isin([nm, 'HW', 'BW', 'TL'])],
        'Test_Results': tests_table([nm, 'HW', 'BW', 'TL', 'BW/TL']),
        'Lab_FoldChange_Repro': FC[FC.endpoint == nm],
        'Sens_Rounding_MC': MC[MC.endpoint == nm],
        'Sens_LeaveOneOut': LOO[LOO.endpoint == nm],
        'Sens_BW_Confound': pd.concat([pd.DataFrame([conf]).T.reset_index().rename(columns={'index': 'quantity', 0: 'value'})
                                       .astype({'value': str}),
                                       ANC.astype(str).rename(columns={'model': 'quantity'})], ignore_index=True)
        if key == 'HW_BW' else ANC,
    }
    notes = {'Test_Results': notes_common + [f'Holm applied within the pre-specified structural family {{HW/TL, HW/BW}}; '
                                             'HW, BW, TL, BW/TL are supporting (unadjusted).'],
             'Sens_Rounding_MC': [f'{N_MC:,} draws; each HW + Uniform(-0.005, +0.005) g independently; worst case = controls '
                                  '+0.005 g, exercise -0.005 g.'],
             'Sens_LeaveOneOut': ['Each mouse removed in turn; exact permutation over all relabellings of the remaining 9 mice.']}
    write_xlsx(os.path.join(OUT, f'{key}_Analysis.xlsx'), sheets, notes)

bp_ind = d[['mouse', 'animal_id', 'group_v2', 'source_id_BP', 'BP_sheet_row', 'BP_systolic', 'BP_diastolic', 'BP_mean',
            'BP_rate', 'BP_flow', 'BP_volume', 'FC_BP_systolic', 'FC_BP_diastolic', 'FC_BP_mean']].rename(columns={
    'mouse': 'Coded mouse no.', 'animal_id': 'Animal ID', 'group_v2': 'Group', 'BP_systolic': 'Systolic (mmHg, inferred)',
    'BP_diastolic': 'Diastolic (mmHg, inferred)', 'BP_mean': 'Mean (mmHg, inferred)', 'BP_rate': 'Rate (bpm, inferred)',
    'BP_flow': 'Flow (unit not stated)', 'BP_volume': 'Volume (unit not stated)', 'FC_BP_systolic': 'SBP fold change',
    'FC_BP_diastolic': 'DBP fold change', 'FC_BP_mean': 'MBP fold change'})
write_xlsx(os.path.join(OUT, 'BP_Analysis.xlsx'), {
    'Individual_Values': bp_ind,
    'Group_Descriptives': desc[desc.endpoint.isin(['SBP', 'DBP', 'MBP', 'BP cuff rate', 'BP flow', 'BP volume'])],
    'Test_Results': tests_table(['SBP', 'DBP', 'MBP', 'BP cuff rate', 'BP flow', 'BP volume']),
    'Column_Checks': bp[['mouse', 'animal_id', 'group_v2', 'pulse_pressure', 'MAP_formula_DBP_plus_PP_over_3', 'Mean_minus_formula',
                         'implied_cycles_SBP_DBP_rate', 'implied_cycles_Mean', 'implied_cycles_min_consistent', 'implied_cycles_Flow_x100', 'Volume_over_Flow']],
    'Rate_vs_ECG_HR': bp[['mouse', 'animal_id', 'group_v2', 'BP_rate', 'ECG_W6_HR_median', 'ECG_W6_HR_IQR', 'ECG_W6_HR_min_segment',
                          'ECG_W6_HR_max_segment', 'ECG_W6_n_segments', 'rate_minus_ECG_HR', 'rate_over_ECG_HR',
                          'rate_below_all_W6_ECG_segments', 'rate_robust_z', 'flag_implausible_cuff_rate']],
    'Sensitivity': S[['endpoint', 'analysis', 'n_ctrl', 'n_ex', 'mean_ctrl', 'mean_ex', 'mean_diff', 'pct_diff', 'pct_diff_boot_lo',
                      'pct_diff_boot_hi', 'perm_p', 'perm_n', 'perm_min_p', 'p_holm_family', 'welch_p', 'MWU_p_exact',
                      'hedges_g', 'g_boot_lo', 'g_boot_hi']],
    'Lab_FoldChange_Repro': FC[FC.endpoint.isin(['SBP', 'DBP', 'MBP'])],
}, {'Test_Results': notes_common + ['Holm within the pre-specified BP family {SBP, DBP, MBP}; rate, flow, volume supporting.',
                                    'Units are not written in pch_BP.xlsx; mmHg/bpm inferred from magnitude; Flow/Volume undefined.'],
    'Column_Checks': ['Mean_minus_formula: reported Mean minus (DBP + (SBP-DBP)/3). implied_cycles: smallest n such that value x n '
                      'is an integer for SBP, DBP and Rate together (consistent with an average of n cycles, or a multiple; inferred).'],
    'Sensitivity': ['Excluding P_A_3 and P_A_5 leaves 4 vs 4 mice: 70 relabellings, minimum two-sided permutation p = 2/70 = 0.029 '
                    '(equal group sizes: each labelling and its complement give the same |difference|).'],
    'Rate_vs_ECG_HR': ['Cuff rate and ECG HR were not measured simultaneously (BP date not stated). rate_robust_z = (rate - median)/(1.4826*MAD) '
                       'across all 10 cuff rates; flagged mice are P_A_3 and P_A_5 (pre-specified in PROJECT_CONTEXT v2).']})

d.drop(columns=['grp']).to_csv(os.path.join(RES, 'endpoint_per_mouse_with_foldchange.csv'), index=False)
json.dump(KEY, open(os.path.join(OUT, 'endpoint_key_numbers.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('done')
