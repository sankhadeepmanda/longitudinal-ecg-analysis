# PLAIN-ENGLISH SUMMARY: Shared helpers for the endpoint analysis: exact permutation test, exact Mann-Whitney, Hedges g with bootstrap and noncentral-t CIs, Holm, figure style.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Shared helpers for Stage 12 (endpoint validation): exact permutation tests, exact Mann-Whitney,
Hedges g with stratified bootstrap and noncentral-t CIs, Holm, descriptives, figure style, xlsx writer.

Group coding: is_ctrl boolean array (True = Control (sedentary), n = 4; False = Exercise-trained, n = 6).
Effect direction everywhere: Exercise minus Control.
"""
import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
SRC = os.path.join(ROOT, '00_New_Source_Inputs')
OUT = os.path.join(ROOT, '11_Experimental_Validation')
RES = os.path.join(OUT, 'Statistical_Results')
FIG = os.path.join(ROOT, '07_Graphs_and_Figures')
for d in (OUT, RES, FIG):
    os.makedirs(d, exist_ok=True)

C_COL, E_COL, NEU, EMPH = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B'
SEED = 20261201
N_BOOT = 10000
EPS = 1e-9


def load_endpoint():
    d = pd.read_csv(os.path.join(OUT, 'endpoint_week6_canonical.csv'))
    d['is_ctrl'] = d.group.eq('Control')
    d['group_v2'] = np.where(d.is_ctrl, 'Control (sedentary)', 'Exercise-trained')
    d = d.sort_values(['is_ctrl', 'mouse'], ascending=[False, True]).reset_index(drop=True)
    return d


def label_matrix(n, k):
    """All C(n,k) assignments of k 'control' labels among n units -> bool array (n_comb x n)."""
    combs = list(itertools.combinations(range(n), k))
    L = np.zeros((len(combs), n), bool)
    for i, c in enumerate(combs):
        L[i, list(c)] = True
    return L


def diff_weights(L):
    """Weights W (n x n_comb) such that x @ W = mean(non-control) - mean(control) for each labelling."""
    k = L.sum(1, keepdims=True)
    m = L.shape[1] - k
    W = np.where(L, -1.0 / k, 1.0 / m)
    return W.T


def perm_test(x, is_ctrl):
    x = np.asarray(x, float); is_ctrl = np.asarray(is_ctrl, bool)
    L = label_matrix(len(x), int(is_ctrl.sum()))
    W = diff_weights(L)
    T = x @ W
    t0 = x[~is_ctrl].mean() - x[is_ctrl].mean()
    p2 = np.mean(np.abs(T) >= abs(t0) - EPS)
    k = int(is_ctrl.sum())
    min_p = (2 if 2 * k == len(x) else 1) / len(T)  # equal group sizes: a labelling and its complement tie in |T|
    return dict(perm_T=t0, perm_p=p2, perm_n=len(T), perm_min_p=min_p,
                perm_rank_extreme=int(np.sum(np.abs(T) >= abs(t0) - EPS)))


def exact_mwu(x, is_ctrl):
    """Exact (conditional on ties) two-sided Mann-Whitney via enumeration of all relabellings of mid-ranks."""
    x = np.asarray(x, float); is_ctrl = np.asarray(is_ctrl, bool)
    r = stats.rankdata(x)
    L = label_matrix(len(x), int(is_ctrl.sum()))
    nE = (~is_ctrl).sum()
    RE = (~L).astype(float) @ r  # rank sum of 'exercise' under each labelling
    U = RE - nE * (nE + 1) / 2
    U0 = r[~is_ctrl].sum() - nE * (nE + 1) / 2
    mu = nE * is_ctrl.sum() / 2
    p = np.mean(np.abs(U - mu) >= abs(U0 - mu) - EPS)
    return dict(MWU_U_exercise=U0, MWU_p_exact=p, MWU_ties=bool(len(np.unique(x)) < len(x)))


def hedges_g(xe, xc):
    ne, nc = len(xe), len(xc)
    sp = np.sqrt(((ne - 1) * np.var(xe, ddof=1) + (nc - 1) * np.var(xc, ddof=1)) / (ne + nc - 2))
    J = 1 - 3 / (4 * (ne + nc) - 9)
    return (np.mean(xe) - np.mean(xc)) / sp * J if sp > 0 else np.nan


def g_nct_ci(g, ne, nc, alpha=0.05):
    """CI for Hedges g by inverting the noncentral t (computed on |t|, mirrored for negative effects)."""
    J = 1 - 3 / (4 * (ne + nc) - 9)
    d = g / J
    s = np.sqrt(1 / ne + 1 / nc)
    t = abs(d / s)
    df = ne + nc - 2
    f = lambda ncp, q: stats.nct.cdf(t, df, ncp) - q
    w = 2 + 6 * np.sqrt(1 + t ** 2 / (2 * df))
    a, b = max(t - w, -2.0), t + w
    lo = optimize.brentq(f, a, b, args=(1 - alpha / 2,)) if f(a, 1 - alpha / 2) > 0 else a
    hi = optimize.brentq(f, a, b, args=(alpha / 2,))
    lo, hi = lo * s * J, hi * s * J
    return (lo, hi) if d >= 0 else (-hi, -lo)


def boot(x, is_ctrl, B=N_BOOT, seed=SEED):
    """Stratified bootstrap (resample within each group). Returns arrays of mean diff, % diff, Hedges g."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); is_ctrl = np.asarray(is_ctrl, bool)
    xc, xe = x[is_ctrl], x[~is_ctrl]
    bc = xc[rng.integers(0, len(xc), (B, len(xc)))]
    be = xe[rng.integers(0, len(xe), (B, len(xe)))]
    md = be.mean(1) - bc.mean(1)
    pdiff = 100 * (be.mean(1) / bc.mean(1) - 1)
    ne, nc = len(xe), len(xc)
    sp = np.sqrt(((ne - 1) * be.var(1, ddof=1) + (nc - 1) * bc.var(1, ddof=1)) / (ne + nc - 2))
    J = 1 - 3 / (4 * (ne + nc) - 9)
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.where(sp > 0, md / sp * J, np.nan)
    return md, pdiff, g


def describe(x):
    x = np.asarray(x, float)
    q1, q3 = np.percentile(x, [25, 75])
    return dict(n=len(x), mean=x.mean(), SD=x.std(ddof=1), SEM=x.std(ddof=1) / np.sqrt(len(x)),
                median=np.median(x), Q1=q1, Q3=q3, IQR=q3 - q1, min=x.min(), max=x.max())


def full_test(x, is_ctrl, name, unit='', family='', B=N_BOOT, seed=SEED):
    x = np.asarray(x, float); is_ctrl = np.asarray(is_ctrl, bool)
    xc, xe = x[is_ctrl], x[~is_ctrl]
    res = dict(endpoint=name, unit=unit, family=family, n_ctrl=len(xc), n_ex=len(xe),
               mean_ctrl=xc.mean(), SD_ctrl=xc.std(ddof=1), mean_ex=xe.mean(), SD_ex=xe.std(ddof=1),
               median_ctrl=np.median(xc), median_ex=np.median(xe))
    res['mean_diff'] = xe.mean() - xc.mean()
    res['pct_diff'] = 100 * (xe.mean() / xc.mean() - 1)
    res.update(perm_test(x, is_ctrl))
    w = stats.ttest_ind(xe, xc, equal_var=False)
    res['welch_t'], res['welch_df'], res['welch_p'] = w.statistic, w.df, w.pvalue
    ci = w.confidence_interval()
    res['welch_diff_lo'], res['welch_diff_hi'] = ci.low, ci.high
    res.update(exact_mwu(x, is_ctrl))
    g = hedges_g(xe, xc)
    res['hedges_g'] = g
    md, pdf, gb = boot(x, is_ctrl, B, seed)
    res['mean_diff_boot_lo'], res['mean_diff_boot_hi'] = np.percentile(md, [2.5, 97.5])
    res['pct_diff_boot_lo'], res['pct_diff_boot_hi'] = np.percentile(pdf, [2.5, 97.5])
    ok = np.isfinite(gb)
    res['g_boot_lo'], res['g_boot_hi'] = np.percentile(gb[ok], [2.5, 97.5])
    res['g_boot_n_degenerate'] = int((~ok).sum())
    res['g_nct_lo'], res['g_nct_hi'] = g_nct_ci(g, len(xe), len(xc)) if np.isfinite(g) else (np.nan, np.nan)
    res['complete_separation'] = bool(xe.min() > xc.max() or xe.max() < xc.min())
    res['n_pairs_ex_gt_ctrl'] = int(sum(a > b for a in xe for b in xc))
    res['n_pairs_tied'] = int(sum(a == b for a in xe for b in xc))
    return res


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1, run)
    return adj


def fmt_p(p):
    return f'{p:.4f}' if p >= 0.0001 else f'{p:.1e}'


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                         'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white'})
    return plt


def spread_x(values, center, width=0.22, tol=None):
    """Deterministic horizontal offsets so tied/near-tied values do not overlap."""
    values = np.asarray(values, float)
    rng = (values.max() - values.min()) or 1.0
    tol = tol if tol is not None else rng * 0.04
    xs = np.full(len(values), center, float)
    order = np.argsort(values)
    clusters, cur = [], [order[0]]
    for i in order[1:]:
        if abs(values[i] - values[cur[-1]]) <= tol:
            cur.append(i)
        else:
            clusters.append(cur); cur = [i]
    clusters.append(cur)
    for cl in clusters:
        k = len(cl)
        if k > 1:
            offs = np.linspace(-width, width, k) if k > 2 else np.array([-width / 2, width / 2])
            for i, o in zip(cl, offs):
                xs[i] = center + o
    return xs


# ------------------------------------------------------------------ xlsx
def write_xlsx(path, sheets, notes=None):
    """sheets: ordered dict name -> DataFrame. Formats header (bold, fill, wrap), freezes panes, sets widths."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    for name, df in sheets.items():
        ws = wb.create_sheet(name[:31])
        start = 1
        if notes and name in notes:
            for line in notes[name]:
                ws.cell(start, 1, line).font = Font(italic=True, color='374151')
                start += 1
            start += 0
        hdr_row = start
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(hdr_row, j, str(c))
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='1F4E5F')
            cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        for i, row in enumerate(df.itertuples(index=False), hdr_row + 1):
            for j, v in enumerate(row, 1):
                if isinstance(v, (np.floating, float)):
                    v = None if not np.isfinite(v) else float(v)
                elif isinstance(v, np.integer):
                    v = int(v)
                elif isinstance(v, np.bool_):
                    v = bool(v)
                cell = ws.cell(i, j, v)
                if isinstance(v, float):
                    cell.number_format = '0.0000' if abs(v) < 10 else '0.00'
        ws.row_dimensions[hdr_row].height = 45
        for j, c in enumerate(df.columns, 1):
            vals = [str(c)] + [str(v) for v in df.iloc[:, j - 1].tolist()[:50]]
            w = min(48, max(9, max(len(v) for v in vals[1:] + [str(c)[:22]]) + 2))
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = ws.cell(hdr_row + 1, 2)
    wb.save(path)
