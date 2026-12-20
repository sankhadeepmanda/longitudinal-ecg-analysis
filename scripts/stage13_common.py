# PLAIN-ENGLISH SUMMARY: Shared helpers for the ECG reanalysis (exact permutation machinery, effect sizes, multiplicity).
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Shared helpers for Stage 13 (revision v2: ECG reanalysis + ML additions).

Read-only use of 03_Cleaned_Data, v1 outputs and 11_Experimental_Validation/endpoint_week6_canonical.csv.
Writes only to 04_Statistical_Analysis/v2, 05_Machine_Learning/v2 and 07_Graphs_and_Figures/S13_*.
"""
import os
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))  # project root (was a hard-coded absolute path)
DATA = ROOT / '03_Cleaned_Data'
STAT1 = ROOT / '04_Statistical_Analysis'
ML1 = ROOT / '05_Machine_Learning'
STAT2 = STAT1 / 'v2'
ML2 = ML1 / 'v2'
FIG = ROOT / '07_Graphs_and_Figures'
ENDPOINT = ROOT / '11_Experimental_Validation' / 'endpoint_week6_canonical.csv'
for d in (STAT2, ML2):
    d.mkdir(exist_ok=True)

SEED = 20261201
C_CTRL, C_EX, GREY, WINE = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B'
GCOL = {'Control': C_CTRL, 'Hypertrophy': C_EX}
GNAME = {'Control': 'Control (sedentary)', 'Hypertrophy': 'Exercise-trained'}
WKL = ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']

CONTROLS = [3, 4, 7, 8]
EXER = [0, 1, 2, 5, 6, 9]
BLIND_CONTROLS = [3, 4, 6, 8]
MICE = list(range(10))
ISC = np.array([m in CONTROLS for m in MICE])            # True = control

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})

# ---------------------------------------------------------------- exact permutation machinery (210 relabellings)
COMBOS = list(itertools.combinations(MICE, 4))
LAB = np.zeros((210, 10), bool)
for _i, _c in enumerate(COMBOS):
    LAB[_i, list(_c)] = True
OBS = [i for i, c in enumerate(COMBOS) if list(c) == CONTROLS][0]
BLIND = [i for i, c in enumerate(COMBOS) if list(c) == BLIND_CONTROLS][0]
TOL = 1e-9


def perm_p(stat_all, obs=OBS, two_sided=True):
    s = np.abs(stat_all) if two_sided else stat_all
    return float(np.mean(s >= s[obs] - TOL * max(1.0, abs(s[obs]))))


def diffmeans_all(Y):
    """Y: 10 x W (rows = mice 0..9). Returns 210 x W of mean(H) - mean(C) for every relabelling."""
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    Lc = LAB.astype(float)
    return (~LAB).astype(float) @ Y / 6.0 - Lc @ Y / 4.0


def exact_perm_p(y, obs=OBS):
    """two-sided exact permutation p for the difference in group means; y = length-10 vector (mice 0..9)."""
    return perm_p(diffmeans_all(np.asarray(y, float))[:, 0], obs=obs)


def hedges_g(c, h):
    c, h = np.asarray(c, float), np.asarray(h, float)
    n1, n2 = len(c), len(h)
    sp = np.sqrt(((n1 - 1) * c.var(ddof=1) + (n2 - 1) * h.var(ddof=1)) / (n1 + n2 - 2))
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    return J * (h.mean() - c.mean()) / sp if sp > 0 else np.nan


def boot_g_bc(c, h, rng, B=5000):
    """Bias-corrected bootstrap CI of Hedges g, resampling mice within groups (same method as v1)."""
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
    return float(np.percentile(g, 100 * a_lo)), float(np.percentile(g, 100 * a_hi))


def welch(c, h):
    r = stats.ttest_ind(h, c, equal_var=False)
    return float(r.statistic), float(r.pvalue)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method='holm')[1]
    return out


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return out


def stars(p):
    if not np.isfinite(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def load_mw():
    return pd.read_csv(DATA / 'mouse_week_long.csv').sort_values(['week', 'mouse'])


def mw_vec(mw, week, col):
    d = mw[mw.week == week].set_index('mouse').loc[MICE]
    return d[col].values.astype(float)


def savefig(fig, name, svg=True):
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    if svg:
        fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return '–'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def md_table(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + ' |')
    return '\n'.join(out)
