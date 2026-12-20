#!/usr/bin/env python
# PLAIN-ENGLISH SUMMARY: STATISTICS. Compares the groups week by week with exact permutation tests over all 210 ways of choosing 4 controls from 10 mice, with Hedges g, bootstrap CIs, Holm/BH corrections, PERMANOVA and individual-onset checks. Fixed seed 20261128.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 3 (longitudinal statistics) and Stage 4 (earliest ECG divergence) with the TRUE labels.

Experimental unit = mouse (n = 10; Control = 3, 4, 7, 8; Hypertrophy = 0, 1, 2, 5, 6, 9).
Primary data = mouse-week MEDIAN summaries in 03_Cleaned_Data/mouse_week_long.csv.

Inputs (read only): 03_Cleaned_Data/{mouse_week_long.csv, recordings_clean.csv, feature_dictionary.csv}
Outputs: 04_Statistical_Analysis/S3_*.csv, S4_*.csv, stats_key_numbers.json
         07_Graphs_and_Figures/S3_*.png|svg, S4_*.png|svg

Run:  .venv/bin/python scripts/stage3_4_statistics.py
"""
import os
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))  # project root (was a hard-coded absolute path)
DATA = ROOT / '03_Cleaned_Data'
OUT = ROOT / '04_Statistical_Analysis'
FIG = ROOT / '07_Graphs_and_Figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 20261128
B_BOOT = 5000
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ style
C_CTRL, C_HYP, C_GREY, C_WINE = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B'
GCOL = {'Control': C_CTRL, 'Hypertrophy': C_HYP}
# display names used in every figure (data files keep the short codes 'Control' / 'Hypertrophy')
GDISP = {'Control': 'Control (sedentary)', 'Hypertrophy': 'Exercise-trained'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'legend.frameon': False, 'svg.fonttype': 'none',
})
WEEKLAB = ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']


def savefig(fig, name, svg=False):
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    if svg:
        fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)
    FIGS.append(name)


FIGS = []


def end_labels(ax, x, ys, labels, colors, frac=0.045, fontsize=10):
    """Direct labels at the line ends, nudged apart vertically so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = frac * (hi - lo)
    order = np.argsort(ys)
    pos = np.array(ys, float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = max(0, pos[-1] - (hi - 0.5 * gap))
    pos -= shift
    for i in range(len(pos) - 2, -1, -1):
        pos[i] = min(pos[i], pos[i + 1] - gap)
    for k, i in enumerate(order):
        ax.annotate(labels[i], (x, ys[i]), xytext=(x + 0.22, pos[k]), textcoords='data', fontsize=fontsize,
                    color=colors[i], va='center', fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color=colors[i], lw=0.6, alpha=0.6, shrinkA=0, shrinkB=2))

# ------------------------------------------------------------------ data
CONTROLS = [3, 4, 7, 8]
HYPS = [0, 1, 2, 5, 6, 9]
BLIND_CONTROLS = [3, 4, 6, 8]
MICE = list(range(10))
WEEKS = list(range(1, 7))
ISC = np.array([m in CONTROLS for m in MICE])          # True = control (true labels)

MAIN = ['HR', 'RR', 'log_HRV', 'CV', 'log_rMSSD', 'pNN50',
        'PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'QTc', 'ST_RRcorr',
        'QT_dispersion', 'QTc_dispersion', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
RAW_EXTRA = ['PR', 'PQ', 'QRS', 'QT', 'ST', 'HRV', 'rMSSD', 'R_amplitude', 'SR_amplitude']
ALLF = MAIN + RAW_EXTRA
SENS_F = MAIN + ['PR', 'PQ', 'QRS', 'QT', 'ST']

fd = pd.read_csv(DATA / 'feature_dictionary.csv').set_index('feature')
UNIT = fd.unit.to_dict()
SHORT = {'HR': 'HR', 'RR': 'RR', 'log_HRV': 'log HRV', 'CV': 'CV', 'log_rMSSD': 'log rMSSD',
         'pNN50': 'pNN6', 'PR_RRcorr': 'PR (RR-corr)', 'PQ_RRcorr': 'PQ (RR-corr)',
         'QRS_RRcorr': 'QRS (RR-corr)', 'QT_RRcorr': 'QT (RR-corr)', 'QTc': 'QTc (Mitchell)',
         'ST_RRcorr': 'ST (RR-corr)', 'QT_dispersion': 'QT dispersion',
         'QTc_dispersion': 'QTc dispersion', 'R_amplitude_weeknorm': 'R amp (week-norm)',
         'SR_amplitude_weeknorm': 'S-R amp (week-norm)', 'PR': 'PR (raw)', 'PQ': 'PQ (raw)',
         'QRS': 'QRS (raw)', 'QT': 'QT (raw)', 'ST': 'ST (raw)', 'HRV': 'HRV', 'rMSSD': 'rMSSD',
         'R_amplitude': 'R amp (raw)', 'SR_amplitude': 'S-R amp (raw)'}


def ulab(k):
    u = UNIT.get(k, '')
    return f'{SHORT[k]} ({u})' if u and u != 'ratio' else (f'{SHORT[k]} (ratio)' if u == 'ratio' else SHORT[k])


mw = pd.read_csv(DATA / 'mouse_week_long.csv').sort_values(['mouse', 'week']).reset_index(drop=True)
rec = pd.read_csv(DATA / 'recordings_clean.csv')
DAYS = (pd.to_datetime(rec.groupby('week').date.min()) - pd.to_datetime(rec[rec.week == 0].date.min())).dt.days
DAYS = DAYS.values.astype(float)            # session day offsets (cohort earliest date per week)
PCT_F = [k for k in ALLF if f'{k}_pct' in mw.columns]


def mat(df, col, weeks):
    """10 x len(weeks) matrix, rows = mouse 0..9."""
    p = df.pivot(index='mouse', columns='week', values=col).reindex(index=MICE, columns=weeks)
    return p.values.astype(float)


# ------------------------------------------------------------------ exact permutation machinery
COMBOS = list(itertools.combinations(MICE, 4))
assert len(COMBOS) == 210
LAB = np.zeros((210, 10), bool)
for i, c in enumerate(COMBOS):
    LAB[i, list(c)] = True
OBS = [i for i, c in enumerate(COMBOS) if list(c) == CONTROLS][0]
BLIND = [i for i, c in enumerate(COMBOS) if list(c) == BLIND_CONTROLS][0]
TOL = 1e-9


def perm_p(stat_all, obs=OBS, two_sided=True):
    s = np.abs(stat_all) if two_sided else stat_all
    return float(np.mean(s >= s[obs] - TOL * max(1.0, abs(s[obs]))))


def diffmeans_all(Y):
    """Y: 10 x W. returns 210 x W (mean H - mean C) for every relabelling."""
    Lc = LAB.astype(float)
    mc = Lc @ Y / 4.0
    mh = (~LAB).astype(float) @ Y / 6.0
    return mh - mc


def pooled_t_all(Y):
    Lc = LAB.astype(float)
    Lh = (~LAB).astype(float)
    mc, mh = Lc @ Y / 4, Lh @ Y / 6
    ssc = Lc @ (Y ** 2) - 4 * mc ** 2
    ssh = Lh @ (Y ** 2) - 6 * mh ** 2
    sp2 = (ssc + ssh) / 8
    with np.errstate(divide='ignore', invalid='ignore'):
        return (mh - mc) / np.sqrt(sp2 * (1 / 4 + 1 / 6))


def hedges_g(c, h):
    c, h = np.asarray(c, float), np.asarray(h, float)
    n1, n2 = len(c), len(h)
    sp = np.sqrt(((n1 - 1) * c.var(ddof=1) + (n2 - 1) * h.var(ddof=1)) / (n1 + n2 - 2))
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    return J * (h.mean() - c.mean()) / sp if sp > 0 else np.nan


def boot_g(c, h, B=B_BOOT, full=False):
    """Bootstrap CI for Hedges g, resampling mice within groups.
    Primary = bias-corrected (BC) percentile interval: with n = 4 / 6 the plain percentile interval is shifted
    away from 0 because resampled SDs shrink; BC re-centres it on the observed g. Plain percentile also returned."""
    c, h = np.asarray(c, float), np.asarray(h, float)
    g0 = hedges_g(c, h)
    cb = c[rng.integers(0, len(c), (B, len(c)))]
    hb = h[rng.integers(0, len(h), (B, len(h)))]
    n1, n2 = len(c), len(h)
    sp = np.sqrt(((n1 - 1) * cb.var(1, ddof=1) + (n2 - 1) * hb.var(1, ddof=1)) / (n1 + n2 - 2))
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    with np.errstate(divide='ignore', invalid='ignore'):
        g = J * (hb.mean(1) - cb.mean(1)) / sp
    g = g[np.isfinite(g)]
    prop = np.clip(np.mean(g < g0), 1 / (2 * len(g)), 1 - 1 / (2 * len(g)))
    z0 = stats.norm.ppf(prop)
    a_lo, a_hi = stats.norm.cdf(2 * z0 + stats.norm.ppf(0.025)), stats.norm.cdf(2 * z0 + stats.norm.ppf(0.975))
    bc = (np.percentile(g, 100 * a_lo), np.percentile(g, 100 * a_hi))
    pc = (np.percentile(g, 2.5), np.percentile(g, 97.5))
    if full:
        return bc[0], bc[1], pc[0], pc[1], B - len(g)
    return bc[0], bc[1], B - len(g)


def nct_ci_g(c, h):
    """Exact (under normality, equal variances) CI for g by inverting the noncentral t distribution."""
    n1, n2 = len(c), len(h)
    g0 = hedges_g(c, h)
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    k = np.sqrt(n1 * n2 / (n1 + n2))
    t0 = g0 / J * k
    df = n1 + n2 - 2
    grid = np.linspace(t0 - 15, t0 + 15, 30001)
    with np.errstate(all='ignore'):
        cdf = stats.nct.cdf(t0, df, grid)
    bad = ~np.isfinite(cdf)                     # scipy returns NaN deep in the tails: fill with the limit
    cdf[bad] = np.where(grid[bad] > t0, 0.0, 1.0)
    cdf = np.minimum.accumulate(cdf)            # cdf is decreasing in ncp
    lo = float(np.interp(-0.975, -cdf, grid))
    hi = float(np.interp(-0.025, -cdf, grid))
    return J * lo / k, J * hi / k


def mwu(c, h):
    r = stats.mannwhitneyu(h, c, alternative='two-sided', method='exact')
    return float(r.statistic), float(r.pvalue)


def signflip_p(x):
    """exact sign-flip permutation p for mean(x)=0, two-sided."""
    x = np.asarray(x, float)
    n = len(x)
    S = np.array(list(itertools.product([1, -1], repeat=n)))
    m = np.abs(S @ x) / n
    return float(np.mean(m >= abs(x.mean()) - 1e-12))


def wilcoxon_exact(x):
    x = np.asarray(x, float)
    if np.allclose(x, 0):
        return np.nan, 1.0
    r = stats.wilcoxon(x, method='exact', zero_method='wilcox')
    return float(r.statistic), float(r.pvalue)


def holm(p):
    return multipletests(p, method='holm')[1]


def bh(p):
    return multipletests(p, method='fdr_bh')[1]


def analyze_delta(D):
    """Core between-group analysis of a 10 x 6 change matrix (W1..W6). Returns dict."""
    dm = diffmeans_all(D)
    pw = np.array([perm_p(dm[:, j]) for j in range(6)])
    t = pooled_t_all(D)
    sumt2 = np.nansum(t ** 2, axis=1)
    p_overall = perm_p(sumt2, two_sided=False)
    early = D[:, :3].mean(1, keepdims=True)
    late = D[:, 3:].mean(1, keepdims=True)
    p_early = perm_p(diffmeans_all(early)[:, 0])
    p_late = perm_p(diffmeans_all(late)[:, 0])
    g = np.array([hedges_g(D[ISC, j], D[~ISC, j]) for j in range(6)])
    return dict(p_week=pw, p_week_holm=holm(pw), sumt2=sumt2[OBS], p_overall=p_overall,
                p_early=p_early, p_late=p_late, g=g, diff=dm[OBS],
                g_early=hedges_g(early[ISC, 0], early[~ISC, 0]),
                g_late=hedges_g(late[ISC, 0], late[~ISC, 0]))


# =================================================================== STAGE 3
print('Stage 3 ...')
# ---------- 1. descriptives
rows = []
for k in ALLF:
    for meas, col in [('raw', f'{k}_median'), ('delta', f'{k}_delta'), ('pct', f'{k}_pct')]:
        if col not in mw.columns:
            continue
        for grp in ['Control', 'Hypertrophy']:
            for w in range(7):
                if meas != 'raw' and w == 0:
                    continue
                x = mw[(mw.group == grp) & (mw.week == w)][col].values
                q1, q3 = np.percentile(x, [25, 75])
                rows.append(dict(feature=k, measure=meas, group=grp, week=w, n=len(x), mean=x.mean(),
                                 SD=x.std(ddof=1), SEM=x.std(ddof=1) / np.sqrt(len(x)),
                                 median=np.median(x), Q1=q1, Q3=q3, IQR=q3 - q1))
desc = pd.DataFrame(rows)
desc.to_csv(OUT / 'S3_descriptives_group_week.csv', index=False)

# ---------- baseline balance (raw week-0 medians), exact permutation + g
rows = []
for k in ALLF:
    x0 = mat(mw, f'{k}_median', [0])
    rows.append(dict(feature=k, main=k in MAIN, base_mean_C=x0[ISC, 0].mean(), base_mean_H=x0[~ISC, 0].mean(),
                     hedges_g=hedges_g(x0[ISC, 0], x0[~ISC, 0]), perm_p=perm_p(diffmeans_all(x0)[:, 0])))
basebal = pd.DataFrame(rows)
basebal.to_csv(OUT / 'S3_baseline_balance.csv', index=False)

# ---------- 2. per-feature inference
D_ = {k: mat(mw, f'{k}_delta', WEEKS) for k in ALLF}
X_ = {k: mat(mw, f'{k}_median', list(range(7))) for k in ALLF}
RES = {k: analyze_delta(D_[k]) for k in ALLF}

class OLSWrap:
    """OLS stand-in used when the random-intercept variance is estimated at 0 and MixedLM cannot be fitted;
    a random-intercept LMM with zero RE variance is exactly OLS on the fixed effects."""
    def __init__(self, r):
        self.r = r
        self.fe_params = r.params
        self.llf = r.llf
        self.scale = r.scale
        self.converged = True

    def cov_params(self):
        return self.r.cov_params()


def fit_lmm(formula, d, reml):
    errs = []
    for meth in (['lbfgs'], ['powell'], ['nm'], ['bfgs'], ['cg']):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = smf.mixedlm(formula, d, groups=d['mouse']).fit(reml=reml, method=meth)
            if np.all(np.isfinite(r.bse_fe)):
                return r, ('' if meth == ['lbfgs'] else f'optimizer fallback {meth[0]}')
        except Exception as e:  # noqa
            errs.append(f'{meth[0]}: {str(e)[:40]}')
    return OLSWrap(smf.ols(formula, d).fit()), 'MixedLM failed with all optimizers (' + errs[0] + ') -> OLS (RE var 0)'


# LMM
lmm_rows, lmm_week = [], {}
for k in ALLF:
    d = mw[mw.week >= 1][['mouse', 'week', 'group', f'{k}_delta']].rename(columns={f'{k}_delta': 'y'}).copy()
    d['H'] = (d.group == 'Hypertrophy').astype(int)
    sc = d.y.std()
    d['y'] = d.y / sc                               # scale for numerical stability; rescale estimates
    note = []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        full, nf = fit_lmm('y ~ H * C(week)', d, reml=True)
        fml, nm_ = fit_lmm('y ~ H * C(week)', d, reml=False)
        rml, nr_ = fit_lmm('y ~ H + C(week)', d, reml=False)
        r0, n0_ = fit_lmm('y ~ C(week)', d, reml=False)
    note += [n for n in (nf, nm_, nr_, n0_) if n]
    for w_ in wl:
        msg = str(w_.message)
        if any(t in msg.lower() for t in ('converge', 'boundary', 'singular', 'hessian')):
            note.append(msg.split('\n')[0][:90])
    is_ols = isinstance(full, OLSWrap)
    fe = full.fe_params
    V = full.cov_params().loc[fe.index, fe.index]
    re_var = 0.0 if is_ols else float(full.cov_re.iloc[0, 0]) * sc ** 2
    resid_var = float(full.scale) * sc ** 2
    singular = is_ols or re_var < 1e-6 * (re_var + resid_var)
    if singular:
        note.append('random-intercept variance ~0 (boundary/singular fit)')
    if (not is_ols) and not full.converged:
        note.append('REML fit not converged')
    inter = [n for n in fe.index if n.startswith('H:')]
    b = fe[inter].values
    Vi = V.loc[inter, inter].values
    wald = float(b @ np.linalg.solve(Vi, b))
    p_wald = float(stats.chi2.sf(wald, len(inter)))
    lr = 2 * (fml.llf - rml.llf)
    p_lr = float(stats.chi2.sf(lr, len(inter)))
    lr6 = 2 * (fml.llf - r0.llf)
    p_lr6 = float(stats.chi2.sf(lr6, len(inter) + 1))
    ests = []
    for w in WEEKS:
        cvec = pd.Series(0.0, index=fe.index)
        cvec['H'] = 1
        if w > 1:
            cvec[f'H:C(week)[T.{w}]'] = 1
        est = float(cvec @ fe) * sc
        se = float(np.sqrt(cvec @ V @ cvec)) * sc
        z = est / se
        ests.append((est, est - 1.96 * se, est + 1.96 * se, float(2 * stats.norm.sf(abs(z)))))
    lmm_week[k] = ests
    lmm_rows.append(dict(feature=k, lmm_ok=True, lmm_model='OLS (RE variance 0)' if is_ols else 'MixedLM',
                         interaction_wald_chi2=wald, interaction_df=len(inter),
                         p_interaction_wald=p_wald, interaction_LR_chi2=lr, p_interaction_LR=p_lr,
                         group_any_week_LR_chi2_6df=lr6, p_group_any_week_LR=p_lr6,
                         random_intercept_var=re_var, residual_var=resid_var, singular=singular,
                         lmm_note='; '.join(dict.fromkeys(note))))
lmm = pd.DataFrame(lmm_rows).set_index('feature')

# per-week table
rows = []
for k in ALLF:
    D = D_[k]
    r = RES[k]
    for j, w in enumerate(WEEKS):
        c, h = D[ISC, j], D[~ISC, j]
        lo, hi, plo, phi, ndrop = boot_g(c, h, full=True)
        nlo, nhi = nct_ci_g(c, h)
        U, pmw = mwu(c, h)
        e = lmm_week.get(k, [(np.nan,) * 4] * 6)[j]
        rows.append(dict(feature=k, main=k in MAIN, week=w, mean_C=c.mean(), SD_C=c.std(ddof=1), mean_H=h.mean(),
                         SD_H=h.std(ddof=1), diff_H_minus_C=h.mean() - c.mean(),
                         perm_p=r['p_week'][j], perm_p_holm=r['p_week_holm'][j],
                         hedges_g=r['g'][j], g_boot_lo=lo, g_boot_hi=hi, g_bootpct_lo=plo, g_bootpct_hi=phi,
                         g_nct_lo=nlo, g_nct_hi=nhi, g_boot_degenerate=ndrop,
                         MW_U=U, MW_p=pmw, LMM_est=e[0], LMM_lo=e[1], LMM_hi=e[2], LMM_p=e[3]))
pw = pd.DataFrame(rows)
# BH across the 16 main features within each week (secondary)
pw['perm_p_BH_features_within_week'] = np.nan
for w in WEEKS:
    m = pw.main & (pw.week == w)
    pw.loc[m, 'perm_p_BH_features_within_week'] = bh(pw.loc[m, 'perm_p'].values)
pw.to_csv(OUT / 'S3_between_group_per_week.csv', index=False)

# overall table
rows = []
for k in ALLF:
    r = RES[k]
    D = D_[k]
    early, late = D[:, :3].mean(1), D[:, 3:].mean(1)
    lo_e, hi_e, _ = boot_g(early[ISC], early[~ISC])
    lo_l, hi_l, _ = boot_g(late[ISC], late[~ISC])
    rows.append(dict(feature=k, main=k in MAIN, sum_t2_obs=r['sumt2'], perm_p_overall_sumt2=r['p_overall'],
                     early_diff=early[~ISC].mean() - early[ISC].mean(), perm_p_early=r['p_early'],
                     g_early=r['g_early'], g_early_lo=lo_e, g_early_hi=hi_e, MW_p_early=mwu(early[ISC], early[~ISC])[1],
                     late_diff=late[~ISC].mean() - late[ISC].mean(), perm_p_late=r['p_late'],
                     g_late=r['g_late'], g_late_lo=lo_l, g_late_hi=hi_l,
                     g_late_nct_lo=nct_ci_g(late[ISC], late[~ISC])[0], g_late_nct_hi=nct_ci_g(late[ISC], late[~ISC])[1],
                     MW_p_late=mwu(late[ISC], late[~ISC])[1]))
ov = pd.DataFrame(rows).set_index('feature').join(lmm)
ov['BH_q_overall'] = np.nan
ov.loc[MAIN, 'BH_q_overall'] = bh(ov.loc[MAIN, 'perm_p_overall_sumt2'].values)
ov['BH_q_late'] = np.nan
ov.loc[MAIN, 'BH_q_late'] = bh(ov.loc[MAIN, 'perm_p_late'].values)
ov['BH_q_LMM_interaction_LR'] = np.nan
okm = [k for k in MAIN if ov.loc[k, 'lmm_ok']]
ov.loc[okm, 'BH_q_LMM_interaction_LR'] = bh(ov.loc[okm, 'p_interaction_LR'].values)
ov.reset_index().to_csv(OUT / 'S3_overall_tests.csv', index=False)

# ---------- within-group change vs baseline
rows = []
for k in ALLF:
    D = D_[k]
    for grp, msk in [('Control', ISC), ('Hypertrophy', ~ISC)]:
        ps = []
        for j, w in enumerate(WEEKS):
            x = D[msk, j]
            W, pw_ = wilcoxon_exact(x)
            sf = signflip_p(x)
            ps.append(sf)
            rows.append(dict(feature=k, main=k in MAIN, group=grp, week=w, n=len(x), mean_change=x.mean(),
                             SD_change=x.std(ddof=1), n_increase=int((x > 0).sum()), n_decrease=int((x < 0).sum()),
                             wilcoxon_W=W, wilcoxon_p_exact=pw_, signflip_p_exact=sf))
wg = pd.DataFrame(rows)
wg['signflip_p_holm'] = np.nan
for (k, grp), idx in wg.groupby(['feature', 'group']).groups.items():
    wg.loc[idx, 'signflip_p_holm'] = holm(wg.loc[idx, 'signflip_p_exact'].values)
wg.to_csv(OUT / 'S3_within_group_change.csv', index=False)

# ---------- 3. early vs late, sustainedness, ranking
rows = []
for k in MAIN:
    r = RES[k]
    p = r['p_week']
    ph = r['p_week_holm']
    sig = p < 0.05
    sigh = ph < 0.05

    def sustained_from(s):
        for j in range(6):
            if s[j:].all():
                return WEEKS[j]
        return None
    late_all = bool(sig[3:].all())
    D = D_[k]
    early, late = D[:, :3].mean(1), D[:, 3:].mean(1)
    # within-mouse early->late change for each group (sign-flip on late - early)
    dl = late - early
    rows.append(dict(feature=k, first_sig_week_unadj=next((w for w, s in zip(WEEKS, sig) if s), None),
                     first_sig_week_holm=next((w for w, s in zip(WEEKS, sigh) if s), None),
                     n_sig_weeks_unadj=int(sig.sum()), n_sig_weeks_holm=int(sigh.sum()),
                     sig_weeks_unadj=','.join(f'W{w}' for w, s in zip(WEEKS, sig) if s),
                     sustained_from_unadj=sustained_from(sig), sustained_from_holm=sustained_from(sigh),
                     sig_all_late_weeks_unadj=late_all, sig_all_late_weeks_holm=bool(sigh[3:].all()),
                     g_early=r['g_early'], perm_p_early=r['p_early'], g_late=r['g_late'], perm_p_late=r['p_late'],
                     g_late_lo=ov.loc[k, 'g_late_lo'], g_late_hi=ov.loc[k, 'g_late_hi'],
                     ctrl_late_minus_early_mean=dl[ISC].mean(), ctrl_late_minus_early_signflip_p=signflip_p(dl[ISC]),
                     hyp_late_minus_early_mean=dl[~ISC].mean(), hyp_late_minus_early_signflip_p=signflip_p(dl[~ISC]),
                     perm_p_overall=r['p_overall'], BH_q_overall=ov.loc[k, 'BH_q_overall']))
el = pd.DataFrame(rows)
el['abs_g_late'] = el.g_late.abs()
el = el.sort_values(['perm_p_late', 'abs_g_late'], ascending=[True, False]).reset_index(drop=True)
el.insert(0, 'rank_late', np.arange(1, len(el) + 1))
el.to_csv(OUT / 'S3_early_late_sustained_ranking.csv', index=False)
RANKED = el.feature.tolist()

# ---------- 4. sensitivity analyses
# (a) mean-based
RES_MEAN = {k: analyze_delta(mat(mw, f'{k}_delta_mean', WEEKS)) for k in SENS_F}
# (b) exclude N<10 recordings and recompute mouse-week medians (week-norm reference recomputed too)
r2 = rec[~(rec.N < 10)].copy()
N_EXCL_LOWN = int((rec.N < 10).sum())
for k in ['R_amplitude', 'SR_amplitude']:
    ref = r2.groupby(['week', 'mouse'])[k].median().groupby('week').median()
    r2[k + '_weeknorm'] = r2[k] / r2.week.map(ref)
med2 = r2.groupby(['mouse', 'week'])[SENS_F].median().reset_index()
base2 = med2[med2.week == 0].set_index('mouse')
for k in SENS_F:
    med2[f'{k}_delta'] = med2[k] - med2.mouse.map(base2[k])
RES_LOWN = {k: analyze_delta(mat(med2, f'{k}_delta', WEEKS)) for k in SENS_F}
rows = []
for k in SENS_F:
    for label, R in [('primary (median)', RES), ('mean instead of median', RES_MEAN),
                     (f'median, excluding {N_EXCL_LOWN} N<10 recordings', RES_LOWN)]:
        r = R[k]
        rows.append(dict(feature=k, analysis=label, perm_p_overall=r['p_overall'], perm_p_late=r['p_late'],
                         g_late=r['g_late'], perm_p_early=r['p_early'], g_early=r['g_early'],
                         sig_weeks_unadj=','.join(f'W{w}' for w, p in zip(WEEKS, r['p_week']) if p < 0.05),
                         first_sig_week_unadj=next((w for w, p in zip(WEEKS, r['p_week']) if p < 0.05), None),
                         first_sig_week_holm=next((w for w, p in zip(WEEKS, r['p_week_holm']) if p < 0.05), None),
                         **{f'g_W{w}': r['g'][j] for j, w in enumerate(WEEKS)},
                         **{f'p_W{w}': r['p_week'][j] for j, w in enumerate(WEEKS)}))
sens = pd.DataFrame(rows)
sens.to_csv(OUT / 'S3_sensitivity.csv', index=False)


def concl(R, k):
    r = R[k]
    return (r['p_overall'] < 0.05, r['p_late'] < 0.05, np.sign(r['g_late']))


sens_change = []
for k in SENS_F:
    for lab, R in [('mean', RES_MEAN), ('lowN_excluded', RES_LOWN)]:
        if concl(RES, k) != concl(R, k):
            sens_change.append(dict(feature=k, analysis=lab,
                                    primary=f"overall p={RES[k]['p_overall']:.3f}, late p={RES[k]['p_late']:.3f}, g_late={RES[k]['g_late']:.2f}",
                                    sensitivity=f"overall p={R[k]['p_overall']:.3f}, late p={R[k]['p_late']:.3f}, g_late={R[k]['g_late']:.2f}"))
sens_change = pd.DataFrame(sens_change, columns=['feature', 'analysis', 'primary', 'sensitivity'])
sens_change.to_csv(OUT / 'S3_sensitivity_conclusion_changes.csv', index=False)

# =================================================================== STAGE 4
print('Stage 4 ...')


def standardise(Y):
    s = Y.std(0, ddof=1)
    keep = s > 0
    return (Y[:, keep] - Y[:, keep].mean(0)) / s[keep]


def permanova_all(Z):
    """Euclidean PERMANOVA pseudo-F for all 210 relabellings. Z: 10 x p standardised."""
    sst = ((Z - Z.mean(0)) ** 2).sum()
    Lc, Lh = LAB.astype(float), (~LAB).astype(float)
    mc, mh = Lc @ Z / 4, Lh @ Z / 6
    ssb = (4 * 6 / 10) * ((mh - mc) ** 2).sum(1)
    ssw = sst - ssb
    return (ssb / 1) / (ssw / 8)


def hotelling_lw_all(Z):
    out = np.empty(210)
    for i in range(210):
        c = LAB[i]
        mc, mh = Z[c].mean(0), Z[~c].mean(0)
        R = np.vstack([Z[c] - mc, Z[~c] - mh])
        S = LedoitWolf(assume_centered=True).fit(R).covariance_ * 10 / 8
        d = mh - mc
        out[i] = (4 * 6 / 10) * d @ np.linalg.solve(S, d)
    return out


SETS = {'all 16 main features': MAIN,
        'excluding HR and RR': [k for k in MAIN if k not in ('HR', 'RR')],
        'reduced non-redundant (8)': ['HR', 'log_HRV', 'log_rMSSD', 'PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr',
                                      'QT_dispersion', 'R_amplitude_weeknorm']}
rows = []
for sname, feats in SETS.items():
    # baseline balance check: raw values at week 0
    Z0 = standardise(np.column_stack([X_[k][:, 0] for k in feats]))
    F0, T0 = permanova_all(Z0), hotelling_lw_all(Z0)
    rows.append(dict(feature_set=sname, scope='baseline raw values (balance check)', week=0,
                     pseudoF=F0[OBS], p_permanova=perm_p(F0, two_sided=False),
                     T2_LW=T0[OBS], p_hotelling_LW=perm_p(T0, two_sided=False),
                     p_permanova_blinded_labels=perm_p(F0, BLIND, two_sided=False),
                     rank_true_labelling_permanova=int((F0 > F0[OBS] + 1e-12).sum() + 1)))
    for scope in ['single week', 'cumulative W1..w']:
        for j, w in enumerate(WEEKS):
            cols = [j] if scope == 'single week' else list(range(j + 1))
            Z = standardise(np.column_stack([D_[k][:, c] for k in feats for c in cols]))
            F, T = permanova_all(Z), hotelling_lw_all(Z)
            rows.append(dict(feature_set=sname, scope=scope, week=w, pseudoF=F[OBS],
                             p_permanova=perm_p(F, two_sided=False), T2_LW=T[OBS],
                             p_hotelling_LW=perm_p(T, two_sided=False),
                             p_permanova_blinded_labels=perm_p(F, BLIND, two_sided=False),
                             rank_true_labelling_permanova=int((F > F[OBS] + 1e-12).sum() + 1)))
mv = pd.DataFrame(rows)
mv['p_permanova_holm_6wk'] = np.nan
for (s, sc_), idx in mv[mv.week > 0].groupby(['feature_set', 'scope']).groups.items():
    mv.loc[idx, 'p_permanova_holm_6wk'] = holm(mv.loc[idx, 'p_permanova'].values)
mv.to_csv(OUT / 'S4_multivariate_permutation.csv', index=False)

# late-phase multivariate (mean W4-W6 change)
Zl = standardise(np.column_stack([D_[k][:, 3:].mean(1) for k in MAIN]))
Fl = permanova_all(Zl)
p_mv_late = perm_p(Fl, two_sided=False)
Ze = standardise(np.column_stack([D_[k][:, :3].mean(1) for k in MAIN]))
Fe = permanova_all(Ze)
p_mv_early = perm_p(Fe, two_sided=False)

# ---------- per-feature onset table
onset = el[['feature', 'first_sig_week_unadj', 'first_sig_week_holm', 'sustained_from_unadj', 'sustained_from_holm',
            'sig_weeks_unadj', 'g_late', 'perm_p_late']].copy()
first_bh = {}
for k in MAIN:
    sub = pw[(pw.feature == k)].sort_values('week')
    first_bh[k] = next((w for w, q in zip(sub.week, sub.perm_p_BH_features_within_week) if q < 0.05), None)
onset['first_sig_week_BH_across_features'] = onset.feature.map(first_bh)
first_w_g = {}
for k in MAIN:
    g = RES[k]['g']
    first_w_g[k] = next((w for w, gg in zip(WEEKS, g) if abs(gg) >= 1.2), None)
onset['first_week_abs_g_ge_1.2'] = onset.feature.map(first_w_g)
onset.to_csv(OUT / 'S4_feature_onset.csv', index=False)

# ---------- individual-mouse onset
# composite: top-4 features by late-phase rank, skipping a feature whose late change
# correlates |rho| > 0.8 with an already selected one; oriented by sign of late g (label-dependent -> caveat)
LATE = {k: D_[k][:, 3:].mean(1) for k in MAIN}
sel = []
for k in RANKED:
    if any(abs(stats.spearmanr(LATE[k], LATE[s])[0]) > 0.8 for s in sel):
        continue
    sel.append(k)
    if len(sel) == 4:
        break
if len(sel) == 0:
    sel = RANKED[:3]
COMP_F = sel
SIGN = {k: np.sign(RES[k]['g_late']) for k in COMP_F}
SCALE = {k: D_[k].std(ddof=1) for k in COMP_F}       # label-free scale: SD of all changes W1-W6, 10 mice
COMP = np.mean([SIGN[k] * D_[k] / SCALE[k] for k in COMP_F], axis=0)   # 10 x 6
COMP0 = np.column_stack([np.zeros(10), COMP])                         # with baseline 0


def ref_pi(ref):
    n = len(ref)
    m, s = ref.mean(), ref.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * s * np.sqrt(1 + 1 / n)
    return m, s, m - half, m + half


ind_rows = []
IND_FEATS = ['composite'] + COMP_F
for f in IND_FEATS:
    D = COMP if f == 'composite' else D_[f]
    sgn = 1 if f == 'composite' else SIGN[f]
    for i in MICE:
        refmask = ISC.copy()
        if ISC[i]:
            refmask[i] = False              # leave-one-out for control mice (false-positive check)
        for j, w in enumerate(WEEKS):
            m, s, lo, hi = ref_pi(D[refmask, j])
            x = D[i, j]
            z = (x - m) / s if s > 0 else np.nan
            outside_dir = (x > hi) if sgn > 0 else (x < lo)
            ind_rows.append(dict(feature=f, mouse=i, group='Control' if ISC[i] else 'Hypertrophy', week=w,
                                 change=x, ref_mean=m, ref_SD=s, PI95_lo=lo, PI95_hi=hi, z_vs_controls=z,
                                 z_oriented=z * sgn, outside_PI_in_effect_direction=bool(outside_dir),
                                 z_oriented_gt2=bool(z * sgn > 2)))
ind = pd.DataFrame(ind_rows)
ind.to_csv(OUT / 'S4_individual_vs_controls.csv', index=False)


def first_sustained(flags):
    flags = np.asarray(flags, bool)
    for j in range(len(flags)):
        if flags[j:].all():
            return WEEKS[j]
    return None


rows = []
for (f, i), sub in ind.groupby(['feature', 'mouse']):
    sub = sub.sort_values('week')
    pi = sub.outside_PI_in_effect_direction.values
    z2 = sub.z_oriented_gt2.values
    rows.append(dict(feature=f, mouse=i, group=sub.group.iloc[0],
                     first_outside_PI=next((w for w, s in zip(WEEKS, pi) if s), None),
                     sustained_outside_PI_from=first_sustained(pi), n_weeks_outside_PI=int(pi.sum()),
                     first_z_gt2=next((w for w, s in zip(WEEKS, z2) if s), None),
                     sustained_z_gt2_from=first_sustained(z2), n_weeks_z_gt2=int(z2.sum()),
                     late_mean_z_oriented=sub.z_oriented.values[3:].mean()))
ind_sum = pd.DataFrame(rows)
ind_sum.to_csv(OUT / 'S4_individual_onset_summary.csv', index=False)

# ---------- per-mouse hinge change-point model, exact over 7! = 5040 orderings
PERMS7 = np.array(list(itertools.permutations(range(7))))
assert len(PERMS7) == 5040
TAUS = DAYS[:-1]                               # hinge at session day 0,5,14,19,26,33


def hinge_stats(Ys):
    """Ys: n x 7 series. returns (max R2 over tau, argmax tau index) for each row."""
    yc = Ys - Ys.mean(1, keepdims=True)
    sst = (yc ** 2).sum(1)
    r2 = []
    for tau in TAUS:
        x = np.maximum(0, DAYS - tau)
        xc = x - x.mean()
        r2.append((yc @ xc) ** 2 / (xc @ xc) / np.where(sst > 0, sst, np.nan))
    r2 = np.array(r2)                          # ntau x n
    return np.nanmax(r2, 0), np.nanargmax(r2, 0)


cp_rows = []
for f in IND_FEATS:
    S = COMP0 if f == 'composite' else np.column_stack([np.zeros(10), D_[f]])
    sgn = 1 if f == 'composite' else SIGN[f]
    for i in MICE:
        y = S[i]
        r2o, ti = hinge_stats(y[None, :])
        r2p, _ = hinge_stats(y[PERMS7])
        p = float(np.mean(r2p >= r2o[0] - 1e-12))
        tau = TAUS[ti[0]]
        x = np.maximum(0, DAYS - tau)
        slope = np.polyfit(x, y, 1)[0]
        cp_rows.append(dict(feature=f, mouse=i, group='Control' if ISC[i] else 'Hypertrophy',
                            hinge_day=tau, hinge_after_session=WEEKLAB[int(np.where(DAYS == tau)[0][0])],
                            slope_after_hinge_per_day=slope, slope_in_effect_direction=bool(np.sign(slope) == sgn),
                            R2=r2o[0], perm_p_5040=p))
cp = pd.DataFrame(cp_rows)
cp.to_csv(OUT / 'S4_changepoint_hinge.csv', index=False)

# ---------- heterogeneity among hypertrophy mice
late_comp = COMP[:, 3:].mean(1)
early_comp = COMP[:, :3].mean(1)
mC, sC, loC, hiC = ref_pi(late_comp[ISC])
het = pd.DataFrame(dict(mouse=MICE, group=np.where(ISC, 'Control', 'Hypertrophy'),
                        early_composite=early_comp, late_composite=late_comp,
                        late_z_vs_controls=(late_comp - mC) / sC))
het['late_outside_control_PI95'] = het.late_composite > hiC
for k in COMP_F:
    het[f'late_change_{k}'] = LATE[k]
het['class'] = np.where(het.group == 'Control', 'control',
                        np.where(het.late_outside_control_PI95, 'beyond control 95% PI',
                                 np.where(het.late_composite > late_comp[ISC].max(), 'beyond all 4 controls (inside PI)',
                                          'within control range')))
het.to_csv(OUT / 'S4_heterogeneity.csv', index=False)
# variance-ratio permutation test (is the hypertrophy response more variable than controls?)
Lc, Lh = LAB.astype(float), (~LAB).astype(float)
vc = (Lc @ late_comp ** 2 - 4 * (Lc @ late_comp / 4) ** 2) / 3
vh = (Lh @ late_comp ** 2 - 6 * (Lh @ late_comp / 6) ** 2) / 5
lvr = np.log(vh / vc)
p_var = perm_p(lvr, two_sided=False)

# composite-score sanity: group test (circular, since features/orientation selected with labels)
p_comp_late = perm_p(diffmeans_all(late_comp[:, None])[:, 0])

# =================================================================== FIGURES
print('Figures ...')
x7 = np.arange(7)


def legend_handles():
    return [Line2D([], [], color=C_CTRL, lw=2.5, label='Control (sedentary), n = 4'),
            Line2D([], [], color=C_HYP, lw=2.5, label='Exercise-trained, n = 6')]


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


# --- F1 individual trajectories (raw medians)
fig, axes = plt.subplots(4, 4, figsize=(17, 14))
for ax, k in zip(axes.flat, MAIN):
    X = X_[k]
    for grp, msk, col in [('Control', ISC, C_CTRL), ('Hypertrophy', ~ISC, C_HYP)]:
        for i in np.where(msk)[0]:
            ax.plot(x7, X[i], color=col, lw=1, alpha=0.35)
        m = X[msk].mean(0)
        se = X[msk].std(0, ddof=1) / np.sqrt(msk.sum())
        ax.plot(x7, m, color=col, lw=2.6)
        ax.fill_between(x7, m - se, m + se, color=col, alpha=0.18, lw=0)
    ax.set_title(SHORT[k], fontsize=13)
    ax.set_ylabel(UNIT.get(k, '') if UNIT.get(k, '') != 'ratio' else 'ratio to week median')
    ax.set_xticks(x7, WEEKLAB)
fig.legend(handles=legend_handles() + [Line2D([], [], color=C_GREY, lw=1, alpha=0.6, label='individual mouse')],
           loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.01), fontsize=12)
fig.suptitle('Individual mouse trajectories (mouse-week medians); thick = group mean ± SEM', y=1.035, fontsize=14)
fig.tight_layout()
savefig(fig, 'S3_individual_trajectories_raw', svg=True)

# --- F1b individual trajectories of change, labelled by mouse id (key features)
KEY = RANKED[:6]
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for ax, k in zip(axes.flat, KEY):
    D = np.column_stack([np.zeros(10), D_[k]])
    for i in MICE:
        col = C_CTRL if ISC[i] else C_HYP
        ax.plot(x7, D[i], color=col, lw=1.4, alpha=0.6, marker='o', ms=3)
    ax.axhline(0, color=C_GREY, lw=0.8, ls=':')
    end_labels(ax, 6, D[:, 6], [str(i) for i in MICE], [C_CTRL if c else C_HYP for c in ISC])
    ax.set_title(SHORT[k])
    ax.set_ylabel(f"Δ from baseline ({UNIT.get(k, '')})")
    ax.set_xticks(x7, WEEKLAB)
    ax.set_xlim(-0.2, 6.75)
fig.legend(handles=legend_handles(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=12)
fig.suptitle('Individual change-from-baseline trajectories, top-6 features by late-phase difference (labels = mouse code)',
             y=1.07, fontsize=14)
fig.tight_layout()
savefig(fig, 'S3_individual_trajectories_change_top6', svg=True)


# --- F2 group mean ± SEM of change with annotations
def group_delta_panel(ax, k, annotate_g=True):
    D = np.column_stack([np.zeros(10), D_[k]])
    for msk, col in [(ISC, C_CTRL), (~ISC, C_HYP)]:
        m = D[msk].mean(0)
        se = D[msk].std(0, ddof=1) / np.sqrt(msk.sum())
        ax.plot(x7, m, color=col, lw=2.4, marker='o', ms=5)
        ax.fill_between(x7, m - se, m + se, color=col, alpha=0.2, lw=0)
    ax.axhline(0, color=C_GREY, lw=0.8, ls=':')
    lo, hi = ax.get_ylim()
    rngy = hi - lo
    ax.set_ylim(lo, hi + 0.22 * rngy)
    for j, w in enumerate(WEEKS):
        p = RES[k]['p_week'][j]
        ph = RES[k]['p_week_holm'][j]
        s = stars(p)
        txt = (s + ('†' if ph < 0.05 else '')) if s else ''
        if annotate_g:
            txt = f"{txt}\ng={RES[k]['g'][j]:.1f}" if txt else f"\ng={RES[k]['g'][j]:.1f}"
        ax.text(w, hi + 0.2 * rngy, txt, ha='center', va='top', fontsize=8.5 if annotate_g else 11,
                color=C_WINE if p < 0.05 else C_GREY)
    ax.set_xticks(x7, WEEKLAB)
    ax.set_title(SHORT[k])
    ax.set_ylabel(f"Δ ({UNIT.get(k, '')})")


fig, axes = plt.subplots(4, 4, figsize=(17, 15))
for ax, k in zip(axes.flat, MAIN):
    group_delta_panel(ax, k, annotate_g=True)
fig.legend(handles=legend_handles(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=12)
fig.suptitle('Change from baseline, group mean ± SEM. Exact permutation (210 relabellings): * p<0.05, ** p<0.01 '
             '(unadjusted); † Holm-adjusted p<0.05 across 6 weeks. g = Hedges g (Exercise − Control)', y=1.05, fontsize=13)
fig.tight_layout()
savefig(fig, 'S3_group_change_mean_sem_all', svg=True)

fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for ax, k in zip(axes.flat, KEY):
    group_delta_panel(ax, k, annotate_g=True)
fig.legend(handles=legend_handles(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=12)
fig.suptitle('Top-6 features: change from baseline (mean ± SEM). * p<0.05, ** p<0.01 exact permutation; '
             '† Holm p<0.05; g = Hedges g', y=1.07, fontsize=13)
fig.tight_layout()
savefig(fig, 'S3_group_change_mean_sem_top6', svg=True)

# --- F3 % change
pct_main = [k for k in MAIN if k in PCT_F and k != 'pNN50']   # pNN6 % change undefined/unstable (baselines near 0)
nr = int(np.ceil(len(pct_main) / 4))
fig, axes = plt.subplots(nr, 4, figsize=(17, 3.6 * nr))
for ax, k in zip(axes.flat, pct_main):
    P = np.column_stack([np.zeros(10), mat(mw, f'{k}_pct', WEEKS)])
    for msk, col in [(ISC, C_CTRL), (~ISC, C_HYP)]:
        m = P[msk].mean(0)
        se = P[msk].std(0, ddof=1) / np.sqrt(msk.sum())
        ax.plot(x7, m, color=col, lw=2.4, marker='o', ms=4)
        ax.fill_between(x7, m - se, m + se, color=col, alpha=0.2, lw=0)
    ax.axhline(0, color=C_GREY, lw=0.8, ls=':')
    ax.set_title(SHORT[k])
    ax.set_ylabel('% change from baseline')
    ax.set_xticks(x7, WEEKLAB)
for ax in list(axes.flat)[len(pct_main):]:
    ax.axis('off')
fig.legend(handles=legend_handles(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=12)
fig.suptitle('Baseline-normalised change (% of each mouse\'s own baseline), group mean ± SEM', y=1.06, fontsize=14)
fig.tight_layout()
savefig(fig, 'S3_pct_change_mean_sem')

# --- F4 heatmap of g
order = RANKED
G = np.array([list(RES[k]['g']) + [RES[k]['g_early'], RES[k]['g_late']] for k in order])
Pm = np.array([list(RES[k]['p_week']) + [RES[k]['p_early'], RES[k]['p_late']] for k in order])
Ph = np.array([list(RES[k]['p_week_holm']) + [np.nan, np.nan] for k in order])
fig, ax = plt.subplots(figsize=(10.5, 9.5))
vmax = np.ceil(np.nanmax(np.abs(G)))
im = ax.imshow(G, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
for a in range(G.shape[0]):
    for b in range(G.shape[1]):
        mark = '†' if Ph[a, b] < 0.05 else ('*' if Pm[a, b] < 0.05 else '')
        col = 'white' if abs(G[a, b]) > 0.6 * vmax else 'black'
        ax.text(b, a, f'{G[a, b]:.1f}{mark}', ha='center', va='center', fontsize=9.5, color=col)
ax.axvline(5.5, color='black', lw=1.5)
ax.set_xticks(range(8), [f'W{w}' for w in WEEKS] + ['Early\nW1–3', 'Late\nW4–6'])
ax.set_yticks(range(len(order)), [SHORT[k] for k in order])
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label('Hedges g (Exercise-trained − Control change)')
ax.set_title('Effect size of group difference in change from baseline\n'
             '* exact permutation p<0.05 (unadjusted); † Holm p<0.05 over 6 weeks', fontsize=12)
fig.tight_layout()
savefig(fig, 'S3_heatmap_hedges_g', svg=True)

# --- F5 forest of late g
fo = el.sort_values('g_late')
fig, ax = plt.subplots(figsize=(9, 8))
yy = np.arange(len(fo))
for y_, (_, r) in zip(yy, fo.iterrows()):
    sig = r.perm_p_late < 0.05
    col = C_WINE if sig else C_GREY
    ax.plot([r.g_late_lo, r.g_late_hi], [y_, y_], color=col, lw=2)
    ax.plot(r.g_late, y_, 'o', color=col, ms=8)
    ax.text(ax.get_xlim()[1] if False else 0, y_, '', fontsize=1)
ax.axvline(0, color='black', lw=0.8)
ax.set_yticks(yy, [f"{SHORT[k]}   p={p:.3f}" for k, p in zip(fo.feature, fo.perm_p_late)])
ax.set_xlabel('Late-phase (mean W4–W6 change) Hedges g, H − C,\nbias-corrected bootstrap 95% CI')
ax.set_title('Late-phase effect sizes (wine = exact permutation p<0.05)')
fig.tight_layout()
savefig(fig, 'S3_forest_late_g', svg=True)

# --- F6 correlation heatmaps
for name, M, ttl in [('S3_corr_baseline', np.column_stack([X_[k][:, 0] for k in MAIN]),
                      'Spearman correlation of baseline values across 10 mice'),
                     ('S3_corr_late_change', np.column_stack([LATE[k] for k in MAIN]),
                      'Spearman correlation of late change (mean W4–W6 Δ) across 10 mice')]:
    R = stats.spearmanr(M).correlation
    pd.DataFrame(R, index=MAIN, columns=MAIN).to_csv(OUT / f'{name}.csv')
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    for a in range(len(MAIN)):
        for b in range(len(MAIN)):
            if a != b:
                ax.text(b, a, f'{R[a, b]:.1f}'.replace('-0.0', '0.0'), ha='center', va='center', fontsize=7.5,
                        color='white' if abs(R[a, b]) > 0.7 else 'black')
    ax.set_xticks(range(len(MAIN)), [SHORT[k] for k in MAIN], rotation=60, ha='right')
    ax.set_yticks(range(len(MAIN)), [SHORT[k] for k in MAIN])
    fig.colorbar(im, ax=ax, shrink=0.8, label='Spearman ρ (n = 10 mice)')
    ax.set_title(ttl)
    fig.tight_layout()
    savefig(fig, name)

# --- F7 PCA of late change
pca = PCA(n_components=3)
Zp = standardise(np.column_stack([LATE[k] for k in MAIN]))
sc_ = pca.fit_transform(Zp)
ev = pca.explained_variance_ratio_
load = pd.DataFrame(pca.components_.T, index=MAIN, columns=['PC1', 'PC2', 'PC3'])
load.to_csv(OUT / 'S3_PCA_late_change_loadings.csv')
pd.DataFrame(sc_, columns=['PC1', 'PC2', 'PC3']).assign(mouse=MICE, group=np.where(ISC, 'Control', 'Hypertrophy')) \
    .to_csv(OUT / 'S3_PCA_late_change_scores.csv', index=False)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=[1.1, 1]))
for i in MICE:
    col = C_CTRL if ISC[i] else C_HYP
    ax.scatter(sc_[i, 0], sc_[i, 1], s=160, color=col, edgecolor='white', lw=1.5, zorder=3)
    ax.annotate(f'{i}', (sc_[i, 0], sc_[i, 1]), xytext=(8, 6), textcoords='offset points', fontsize=12,
                fontweight='bold', color=col)
ax.axhline(0, color=C_GREY, lw=0.6, ls=':')
ax.axvline(0, color=C_GREY, lw=0.6, ls=':')
ax.set_xlabel(f'PC1 ({100 * ev[0]:.0f}% variance)')
ax.set_ylabel(f'PC2 ({100 * ev[1]:.0f}% variance)')
ax.set_title('Exploratory unsupervised PCA of late change\n(standardised mean W4–W6 Δ, 16 features; colour added after fitting)',
             fontsize=12)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C_CTRL, ms=10, label='Control'),
                   Line2D([], [], marker='o', ls='', color=C_HYP, ms=10, label='Exercise-trained')], loc='best')
lo_ = load.reindex(load.PC1.abs().sort_values().index)
ax2.barh([SHORT[k] for k in lo_.index], lo_.PC1, color=C_GREY)
ax2.axvline(0, color='black', lw=0.8)
ax2.set_xlabel('PC1 loading')
ax2.set_title('PC1 loadings')
fig.tight_layout()
savefig(fig, 'S3_PCA_late_change', svg=True)

# --- F8 box/strip per week, top features
TOP4 = COMP_F[:4]   # top non-redundant features by late-phase rank (|rho|<=0.8 between them)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ax, k in zip(axes.flat, TOP4):
    D = D_[k]
    for j, w in enumerate(WEEKS):
        for off, msk, col in [(-0.18, ISC, C_CTRL), (0.18, ~ISC, C_HYP)]:
            v = D[msk, j]
            bp = ax.boxplot(v, positions=[w + off], widths=0.3, patch_artist=True, showfliers=False,
                            medianprops=dict(color='black', lw=1.5))
            for b in bp['boxes']:
                b.set(facecolor=col, alpha=0.3, edgecolor=col)
            for part in ['whiskers', 'caps']:
                for l_ in bp[part]:
                    l_.set(color=col)
            jit = (np.random.default_rng(j).random(len(v)) - 0.5) * 0.12
            ax.scatter(w + off + jit, v, color=col, s=28, zorder=3, edgecolor='white', lw=0.6)
    ytop = ax.get_ylim()[1]
    for j, w in enumerate(WEEKS):
        p = RES[k]['p_week'][j]
        if p < 0.05:
            ax.text(w, ytop, stars(p), ha='center', va='bottom', color=C_WINE, fontsize=14)
    ax.axhline(0, color=C_GREY, lw=0.8, ls=':')
    ax.set_xticks(WEEKS, [f'W{w}' for w in WEEKS])
    ax.set_title(SHORT[k], pad=14)
    ax.set_ylabel(f"Δ from baseline ({UNIT.get(k, '')})")
fig.legend(handles=[Patch(color=C_CTRL, alpha=0.5, label='Control (n=4)'),
                    Patch(color=C_HYP, alpha=0.5, label='Exercise-trained (n=6)')],
           loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=12)
fig.suptitle('Weekly change from baseline, top-4 non-redundant features (* p<0.05, ** p<0.01 exact permutation)', y=1.06,
             fontsize=14)
fig.tight_layout()
savefig(fig, 'S3_boxstrip_top4')

# --- F9 sensitivity: late g across analyses
fig, ax = plt.subplots(figsize=(10, 9))
fs = [k for k in RANKED] + ['PR', 'PQ', 'QRS', 'QT', 'ST']
yy = np.arange(len(fs))[::-1]
for (lab, R, mk, col) in [('primary (median)', RES, 'o', 'black'), ('mean', RES_MEAN, 's', C_WINE),
                          (f'excl. N<10 recordings', RES_LOWN, '^', C_GREY)]:
    ax.scatter([R[k]['g_late'] for k in fs], yy, marker=mk, s=55, color=col, label=lab, alpha=0.85,
               facecolor='none' if mk != 'o' else col, lw=1.6)
ax.axvline(0, color='black', lw=0.8)
ax.set_yticks(yy, [SHORT[k] for k in fs])
ax.set_xlabel('Late-phase Hedges g (H − C)')
ax.set_title('Sensitivity of late-phase effect sizes')
ax.axhline(yy[len(RANKED)] + 0.5, color=C_GREY, lw=0.8, ls='--')
ax.text(ax.get_xlim()[0], yy[len(RANKED)] + 0.55, ' uncorrected intervals (descriptive)', fontsize=9, color=C_GREY, va='bottom')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=3)
fig.tight_layout()
savefig(fig, 'S3_sensitivity_late_g')

# --- F10 within-group change (controls also change?)
fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), sharey=True)
for ax, grp in zip(axes, ['Control', 'Hypertrophy']):
    sub = wg[(wg.group == grp) & wg.main]
    M = sub.pivot(index='feature', columns='week', values='mean_change').reindex(RANKED)
    sdall = np.array([D_[k].std(ddof=1) for k in RANKED])[:, None]
    Zm = M.values / sdall
    P = sub.pivot(index='feature', columns='week', values='signflip_p_exact').reindex(RANKED).values
    im = ax.imshow(Zm, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    for a in range(Zm.shape[0]):
        for b in range(6):
            if grp == 'Hypertrophy' and P[a, b] < 0.05:
                ax.text(b, a, '*', ha='center', va='center', fontsize=18, color='black')
            if grp == 'Control' and P[a, b] <= 0.125 + 1e-9:
                ax.text(b, a, '○', ha='center', va='center', fontsize=14, color='black')
    ax.set_xticks(range(6), [f'W{w}' for w in WEEKS])
    ax.set_yticks(range(len(RANKED)), [SHORT[k] for k in RANKED])
    ax.set_title(f'{GDISP[grp]} (n={4 if grp == "Control" else 6})', color=GCOL[grp])
cb = fig.colorbar(im, ax=axes, shrink=0.8)
cb.set_label('mean within-group change / SD of all changes')
fig.suptitle('Within-group change from baseline (colour = mean change / SD of all changes)\n'
             'Exercise-trained: * exact sign-flip p<0.05 (min attainable 0.031).  Control: ○ all 4 mice changed in the same '
             'direction (p = 0.125, the minimum attainable with n=4)', fontsize=12, y=0.99)
savefig(fig, 'S3_within_group_change_heatmap')

# --- S4 F1 multivariate p by week
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
for ax, scope in zip(axes, ['single week', 'cumulative W1..w']):
    for (sname, col, mk) in [('all 16 main features', 'black', 'o'), ('excluding HR and RR', C_WINE, 's'),
                             ('reduced non-redundant (8)', C_GREY, '^')]:
        sub = mv[(mv.feature_set == sname) & (mv.scope == scope)]
        ax.plot(sub.week, sub.p_permanova, marker=mk, color=col, lw=2, ms=7, label=f'{sname}')
    sub = mv[(mv.feature_set == 'all 16 main features') & (mv.scope == scope)]
    ax.plot(sub.week, sub.p_hotelling_LW, marker='D', color=C_HYP, lw=1.5, ls='--', ms=6,
            label='all 16, Hotelling T² (Ledoit-Wolf)')
    ax.axhline(0.05, color=C_GREY, ls=':', lw=1)
    ax.axhline(1 / 210, color=C_GREY, ls='--', lw=0.8)
    ax.text(1, 1 / 210 * 1.15, 'min attainable p = 1/210', fontsize=9, color=C_GREY, va='bottom')
    ax.set_yscale('log')
    ax.set_xticks(WEEKS, [f'W{w}' if scope == 'single week' else f'W1–{w}' for w in WEEKS])
    ax.set_title(f'{scope}')
    ax.set_xlabel('Week')
axes[0].set_ylabel('Exact permutation p (210 relabellings)')
handles_, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles_, labels_, loc='upper center', bbox_to_anchor=(0.5, -0.0), ncol=4, fontsize=10.5)
fig.suptitle('Multivariate group separation of change vectors (PERMANOVA, Euclidean on standardised Δ)', y=1.02)
fig.tight_layout()
savefig(fig, 'S4_multivariate_permutation_p', svg=True)

# --- S4 F2 individual composite vs control PI
fig, ax = plt.subplots(figsize=(11, 6.5))
for j, w in enumerate(WEEKS):
    m, s, lo, hi = ref_pi(COMP[ISC, j])
    ax.plot([w - 0.3, w + 0.3], [hi, hi], color=C_CTRL, lw=1.5, ls='--')
    ax.plot([w - 0.3, w + 0.3], [lo, lo], color=C_CTRL, lw=1.5, ls='--')
    ax.fill_between([w - 0.3, w + 0.3], lo, hi, color=C_CTRL, alpha=0.08, lw=0)
for i in MICE:
    col = C_CTRL if ISC[i] else C_HYP
    ax.plot(x7, COMP0[i], color=col, lw=1.6 if not ISC[i] else 1.1, alpha=0.75, marker='o', ms=4)
ax.axhline(0, color=C_GREY, lw=0.8, ls=':')
ax.set_xticks(x7, WEEKLAB)
ax.set_xlim(-0.2, 6.75)
end_labels(ax, 6, COMP0[:, 6], [str(i) for i in MICE], [C_CTRL if c else C_HYP for c in ISC], frac=0.035, fontsize=11)
ax.set_ylabel('Composite change score (SD units;\npositive = exercise-group direction)')
ax.set_title(f'Per-mouse composite score ({", ".join(SHORT[k] for k in COMP_F)})\n'
             'dashed band = 95% prediction interval from the 4 controls at each week', fontsize=12)
ax.legend(handles=legend_handles() + [Patch(facecolor=C_CTRL, alpha=0.15, edgecolor=C_CTRL, ls='--',
                                            label='control 95% PI')], loc='upper left')
fig.tight_layout()
savefig(fig, 'S4_individual_composite_vs_control_PI', svg=True)

# --- S4 F3 heterogeneity bar
hs = het.sort_values('late_composite')
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh([f'mouse {m}' for m in hs.mouse], hs.late_composite,
        color=[GCOL[g] for g in hs.group])
for yb, v in enumerate(hs.late_composite):
    ax.text(v + (0.05 if v >= 0 else -0.05), yb, f'{v:+.2f}', va='center', ha='left' if v >= 0 else 'right', fontsize=9.5)
ax.axvline(hiC, color=C_CTRL, ls='--', lw=1.2)
ax.axvline(loC, color=C_CTRL, ls='--', lw=1.2)
ax.axvline(late_comp[ISC].max(), color=C_GREY, ls=':', lw=1.2)
ax.text(hiC, len(hs) - 0.4, ' control 95% PI', color=C_CTRL, fontsize=9.5, va='bottom', ha='right')
ax.text(late_comp[ISC].max(), -0.9, ' max of controls', color=C_GREY, fontsize=9.5, va='bottom')
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Late composite change score (mean W4–W6, SD units)')
ax.set_title('Individual late composite score (positive = exercise-group direction)\ndashed = control 95% prediction interval', fontsize=12)
ax.legend(handles=[Patch(color=C_CTRL, label='Control (sedentary)'), Patch(color=C_HYP, label='Exercise-trained')], loc='lower right')
fig.tight_layout()
savefig(fig, 'S4_heterogeneity_late_composite')

# --- S4 F4 onset map: per feature per week significance
fig, ax = plt.subplots(figsize=(9.5, 8.5))
Pw = np.array([RES[k]['p_week'] for k in RANKED])
Phh = np.array([RES[k]['p_week_holm'] for k in RANKED])
cat = np.where(Phh < 0.05, 2, np.where(Pw < 0.05, 1, 0))
from matplotlib.colors import ListedColormap
ax.imshow(cat, cmap=ListedColormap(['#F3F4F6', '#9FD3E0', C_HYP]), vmin=0, vmax=2, aspect='auto')
for a in range(cat.shape[0]):
    for b in range(6):
        ax.text(b, a, f'{Pw[a, b]:.3f}', ha='center', va='center', fontsize=9,
                color='white' if cat[a, b] == 2 else 'black')
ax.set_xticks(range(6), [f'W{w}' for w in WEEKS])
ax.set_yticks(range(len(RANKED)), [SHORT[k] for k in RANKED])
ax.legend(handles=[Patch(color='#F3F4F6', label='p ≥ 0.05'), Patch(color='#9FD3E0', label='p < 0.05 unadjusted'),
                   Patch(color=C_HYP, label='Holm p < 0.05 (6 weeks)')], loc='upper center',
          bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=10)
ax.set_title('Per-week exact permutation p for group difference in change', fontsize=12)
fig.tight_layout()
savefig(fig, 'S4_onset_map_feature_week', svg=True)

# =================================================================== KEY NUMBERS
print('Key numbers ...')


def fnum(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(round(float(x), 5))
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


mvd = mv.set_index(['feature_set', 'scope', 'week'])
key = dict(
    labels=dict(control=CONTROLS, hypertrophy=HYPS, blinded_controls_previous=BLIND_CONTROLS),
    n_relabellings=210, min_perm_p=1 / 210, session_days=DAYS.tolist(), seed=SEED, bootstrap_B=B_BOOT,
    n_recordings_lowN_excluded_in_sensitivity=N_EXCL_LOWN,
    features_main=MAIN,
    overall={k: dict(perm_p_sumt2=fnum(ov.loc[k, 'perm_p_overall_sumt2']), BH_q=fnum(ov.loc[k, 'BH_q_overall']),
                     LMM_interaction_LR_p=fnum(ov.loc[k, 'p_interaction_LR']),
                     LMM_interaction_wald_p=fnum(ov.loc[k, 'p_interaction_wald']),
                     LMM_singular=fnum(ov.loc[k, 'singular']),
                     g_early=fnum(ov.loc[k, 'g_early']), perm_p_early=fnum(ov.loc[k, 'perm_p_early']),
                     g_late=fnum(ov.loc[k, 'g_late']), g_late_CI=[fnum(ov.loc[k, 'g_late_lo']), fnum(ov.loc[k, 'g_late_hi'])],
                     perm_p_late=fnum(ov.loc[k, 'perm_p_late']), BH_q_late=fnum(ov.loc[k, 'BH_q_late']),
                     late_diff=fnum(ov.loc[k, 'late_diff']))
             for k in MAIN},
    per_week={k: dict(perm_p=[fnum(x) for x in RES[k]['p_week']], perm_p_holm=[fnum(x) for x in RES[k]['p_week_holm']],
                      g=[fnum(x) for x in RES[k]['g']]) for k in MAIN},
    ranking_late=RANKED,
    onset=onset.set_index('feature').applymap(fnum).to_dict(orient='index') if hasattr(onset, 'applymap') else None,
    multivariate={f'{s}|{sc}': {int(w): dict(p_permanova=fnum(mvd.loc[(s, sc, w), 'p_permanova']),
                                             p_hotelling_LW=fnum(mvd.loc[(s, sc, w), 'p_hotelling_LW']),
                                             p_blinded_labels=fnum(mvd.loc[(s, sc, w), 'p_permanova_blinded_labels']),
                                             rank_true=fnum(mvd.loc[(s, sc, w), 'rank_true_labelling_permanova']))
                                  for w in (WEEKS if sc != 'baseline raw values (balance check)' else [0])}
                  for (s, sc) in mv.groupby(['feature_set', 'scope']).groups.keys()},
    multivariate_late_mean_p=p_mv_late, multivariate_early_mean_p=p_mv_early,
    composite_features=COMP_F, composite_signs={k: int(SIGN[k]) for k in COMP_F},
    composite_late_perm_p_circular=p_comp_late,
    heterogeneity=dict(control_PI95=[loC, hiC], late_composite={int(m): float(v) for m, v in zip(MICE, late_comp)},
                       classes=het.set_index('mouse')['class'].to_dict(), variance_ratio_perm_p=p_var,
                       var_ratio_H_over_C=float(np.exp(lvr[OBS]))),
    sensitivity_conclusion_changes=sens_change.to_dict(orient='records'),
    pca_explained_variance=[float(v) for v in ev],
)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    key['onset'] = {k: {c: fnum(v) for c, v in row.items()} for k, row in onset.set_index('feature').iterrows()}
with open(OUT / 'stats_key_numbers.json', 'w') as f:
    json.dump(key, f, indent=1, default=lambda o: fnum(o) if not isinstance(o, (list, dict)) else o)
pd.Series(FIGS).to_csv(OUT / 'S3_S4_figure_list.csv', index=False, header=['figure'])
print('done; figures:', len(FIGS))
