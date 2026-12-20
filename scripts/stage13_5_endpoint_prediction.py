# PLAIN-ENGLISH SUMMARY: Does the ECG predict Week-6 heart mass? Nested leave-one-mouse-out ridge regression with endpoint permutation and a group-only comparator.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13 / Phase 8B: does the ECG at week w predict the Week-6 cardiac-growth endpoint?

Target: Week-6 HW/TL (mg/mm, primary) and HW/BW (mg/g, secondary) from
11_Experimental_Validation/endpoint_week6_canonical.csv (read only; join on `mouse`, animal_id cross-checked).
Features (pre-specified, 5): HR, log_HRV, log_rMSSD, QRS_RRcorr, QT_RRcorr; Δ from own baseline for W1..W6,
absolute baseline medians for Base (negative control: before any training).

Pipeline (mouse = unit, everything inside the training fold):
  outer leave-one-mouse-out (10 folds) -> z-scoring fitted on the 9 training mice -> ridge regression with
  alpha chosen from {0.01, 0.1, 1, 10, 100} by inner leave-one-out over the 9 training mice (each inner fold
  re-standardises on its 8 mice) -> refit on 9 -> predict the held-out mouse.
Metrics: LOMO predictive R² = 1 − Σ(y−ŷ)²/Σ(y−ȳ)² (an intercept-only LOMO model scores 1 − (n/(n−1))² = −0.235),
  MAE, Spearman ρ(ŷ, y).
Inference: B = 2000 permutations of the endpoint across mice, whole pipeline refitted; p = (1 + #{null ≥ obs})/(B + 1).
Comparators: group-only model (LOMO: held-out mouse predicted by its group's training mean);
  ECG + group (group coefficient unpenalised, ECG ridge-penalised, same nesting); incremental value of ECG beyond
  group tested by permuting ECG rows WITHIN group (B = 2000) and refitting: statistic ΔR² = R²(ECG+group) − R²(group).
Within-group (exploratory): exact Spearman ρ of each ECG feature with the endpoint inside the Exercise-trained group
  (n = 6, all 720 orderings) and inside Controls (n = 4, 24 orderings), with BH across the table.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import (ML2, ENDPOINT, MICE, ISC, SEED, C_CTRL, C_EX, GREY, WINE, WKL, load_mw, mw_vec,  # noqa: E402
                            bh, savefig, md_table, fmt_p)

B = 2000
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
FE = ['HR', 'log_HRV', 'log_rMSSD', 'QRS_RRcorr', 'QT_RRcorr']
FLAB = {'HR': 'HR', 'log_HRV': 'log HRV', 'log_rMSSD': 'log rMSSD', 'QRS_RRcorr': 'QRS RR-corr', 'QT_RRcorr': 'QT RR-corr'}
TARGETS = {'HW_TL_mg_per_mm': 'HW/TL (mg/mm)', 'HW_BW_mg_per_g': 'HW/BW (mg/g)'}

mw = load_mw()
ep = pd.read_csv(ENDPOINT).set_index('mouse').loc[MICE]
ids = mw[mw.week == 0].set_index('mouse').loc[MICE].animal_id
assert (ids.values == ep.animal_id.values).all(), 'join mismatch'
assert ((ep.group == 'Control').values == ISC).all()
G = (~ISC).astype(float)                       # 1 = Exercise-trained


def X_week(w):
    return np.column_stack([mw_vec(mw, w, f + ('_median' if w == 0 else '_delta')) for f in FE])


# ------------------------------------------------------------------ ridge machinery (numpy, closed form)
def _fit(X, y, alpha, n_free):
    """standardise on these rows; first n_free columns unpenalised. returns predictor function."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ym = y.mean()
    pen = np.full(X.shape[1], alpha)
    pen[:n_free] = 0.0
    beta = np.linalg.solve(Z.T @ Z + np.diag(pen) + 1e-10 * np.eye(X.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ym + ((Xn - mu) / sd) @ beta


def _inner_alpha(X, y, n_free):
    n = len(y)
    err = np.zeros(len(ALPHAS))
    for i in range(n):
        tr = np.arange(n) != i
        for a, al in enumerate(ALPHAS):
            err[a] += (_fit(X[tr], y[tr], al, n_free)(X[i:i + 1])[0] - y[i]) ** 2
    return ALPHAS[int(np.argmin(err))]


def lomo_ridge(X, y, n_free=0):
    pred, alphas = np.zeros(10), []
    for i in MICE:
        tr = np.arange(10) != i
        al = _inner_alpha(X[tr], y[tr], n_free)
        alphas.append(al)
        pred[i] = _fit(X[tr], y[tr], al, n_free)(X[i:i + 1])[0]
    return pred, alphas


def lomo_group(y):
    pred = np.zeros(10)
    for i in MICE:
        tr = np.arange(10) != i
        pred[i] = y[tr & (G == G[i])].mean()
    return pred


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def metr(y, p):
    return dict(R2=r2(y, p), MAE=float(np.mean(np.abs(y - p))), rho=float(stats.spearmanr(p, y).statistic))


rng = np.random.default_rng(SEED)
PERM_Y = [rng.permutation(10) for _ in range(B)]
ci, ei = np.where(ISC)[0], np.where(~ISC)[0]
PERM_WG = []
for _ in range(B):
    idx = np.arange(10)
    idx[ci] = rng.permutation(ci)
    idx[ei] = rng.permutation(ei)
    PERM_WG.append(idx)


def _null_ecg(X, y, perm):
    yp = y[perm]
    p, _ = lomo_ridge(X, yp)
    return r2(yp, p), stats.spearmanr(p, yp).statistic


def _null_group(y, perm):
    yp = y[perm]
    p = lomo_group(yp)
    return r2(yp, p)


def _null_incr(X, y, r2g, perm):
    Xp = X[perm]
    p, _ = lomo_ridge(np.column_stack([G, Xp]), y, n_free=1)
    return r2(y, p) - r2g


rows, preds, nulls = [], [], {}
for tcol, tlab in TARGETS.items():
    y = ep[tcol].values.astype(float)
    pg = lomo_group(y)
    mg = metr(y, pg)
    ng = np.array(Parallel(n_jobs=16)(delayed(_null_group)(y, pp) for pp in PERM_Y))
    p_g = (1 + np.sum(ng >= mg['R2'] - 1e-12)) / (B + 1)
    for w in range(7):
        X = X_week(w)
        pe, al = lomo_ridge(X, y)
        me = metr(y, pe)
        res = np.array(Parallel(n_jobs=16)(delayed(_null_ecg)(X, y, pp) for pp in PERM_Y))
        p_r2 = (1 + np.sum(res[:, 0] >= me['R2'] - 1e-12)) / (B + 1)
        p_rho = (1 + np.sum(res[:, 1] >= me['rho'] - 1e-12)) / (B + 1)
        pc, alc = lomo_ridge(np.column_stack([G, X]), y, n_free=1)
        mc = metr(y, pc)
        dr2 = mc['R2'] - mg['R2']
        ni = np.array(Parallel(n_jobs=16)(delayed(_null_incr)(X, y, mg['R2'], pp) for pp in PERM_WG))
        p_inc = (1 + np.sum(ni >= dr2 - 1e-12)) / (B + 1)
        nulls[(tcol, w)] = res[:, 0]
        rows.append(dict(target=tcol, week=WKL[w], features='absolute (neg. control)' if w == 0 else 'Δ from baseline',
                         ECG_R2=me['R2'], ECG_MAE=me['MAE'], ECG_rho=me['rho'], ECG_perm_p_R2=p_r2,
                         ECG_perm_p_rho=p_rho, null_R2_median=float(np.median(res[:, 0])),
                         alpha_mode=float(pd.Series(al).mode().iloc[0]),
                         group_R2=mg['R2'], group_MAE=mg['MAE'], group_rho=mg['rho'], group_perm_p_R2=p_g,
                         ECGplusGroup_R2=mc['R2'], ECGplusGroup_MAE=mc['MAE'], ECGplusGroup_rho=mc['rho'],
                         delta_R2_beyond_group=dr2, p_incremental_withingroup_perm=p_inc))
        for m in MICE:
            preds.append(dict(target=tcol, week=WKL[w], mouse=m, group='Control' if ISC[m] else 'Exercise-trained',
                              observed=y[m], pred_ECG=pe[m], pred_group=pg[m], pred_ECG_group=pc[m]))
        print(tcol, WKL[w], {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)

res = pd.DataFrame(rows)
res.to_csv(ML2 / 'S13_endpoint_prediction.csv', index=False)
pd.DataFrame(preds).to_csv(ML2 / 'S13_endpoint_prediction_per_mouse.csv', index=False)
md = pd.DataFrame({
    'Target': res.target.map({'HW_TL_mg_per_mm': 'HW/TL', 'HW_BW_mg_per_g': 'HW/BW'}), 'Week': res.week,
    'ECG: LOMO R²': res.ECG_R2.map('{:.2f}'.format), 'ECG: MAE': res.ECG_MAE.map('{:.3f}'.format),
    'ECG: ρ': res.ECG_rho.map('{:.2f}'.format), 'ECG: perm p (R²)': res.ECG_perm_p_R2.map(fmt_p),
    'ECG: perm p (ρ)': res.ECG_perm_p_rho.map(fmt_p),
    'Group only: R² (p)': [f'{a:.2f} ({fmt_p(b)})' for a, b in zip(res.group_R2, res.group_perm_p_R2)],
    'ECG+group: R²': res.ECGplusGroup_R2.map('{:.2f}'.format),
    'ΔR² beyond group (within-group perm p)': [f'{a:+.2f} ({fmt_p(b)})' for a, b in
                                               zip(res.delta_R2_beyond_group, res.p_incremental_withingroup_perm)]})
(ML2 / 'S13_endpoint_prediction.md').write_text(md_table(md))
print(md.to_string())

# ------------------------------------------------------------------ within-group exact Spearman
PERM6 = np.array(list(itertools.permutations(range(6))))
PERM4 = np.array(list(itertools.permutations(range(4))))


def exact_spearman(x, y, perms):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r0 = stats.spearmanr(rx, ry).statistic
    null = np.array([np.corrcoef(rx, ry[p])[0, 1] for p in perms])
    return float(r0), float(np.mean(np.abs(null) >= abs(r0) - 1e-12))


wg = []
for tcol in TARGETS:
    y = ep[tcol].values.astype(float)
    for w in range(7):
        X = X_week(w)
        for j, f in enumerate(FE):
            re_, pe_ = exact_spearman(X[ei, j], y[ei], PERM6)
            rc_, pc_ = exact_spearman(X[ci, j], y[ci], PERM4)
            wg.append(dict(target=tcol, week=WKL[w], feature=f, rho_exercise_n6=re_, p_exact_exercise=pe_,
                           rho_control_n4=rc_, p_exact_control=pc_))
wg = pd.DataFrame(wg)
wg['BH_exercise_all'] = bh(wg.p_exact_exercise.values)
wg.to_csv(ML2 / 'S13_endpoint_withingroup_correlations.csv', index=False)
top = wg[wg.p_exact_exercise < 0.05]
print('within-exercise p<0.05:\n', top.to_string(), '\nmin BH', wg.BH_exercise_all.min())
hw_vals = {g: sorted(ep[ep.group == g].HW_mg.tolist()) for g in ['Control', 'Hypertrophy']}
summ = dict(B=B, alphas=ALPHAS.tolist(), intercept_only_LOMO_R2=float(1 - (10 / 9) ** 2),
            HW_mg_values_by_group=hw_vals,
            HW_TL_by_group={g: ep[ep.group == g].HW_TL_mg_per_mm.round(3).tolist() for g in ['Control', 'Hypertrophy']},
            HW_TL_complete_separation=bool(ep[ep.group == 'Hypertrophy'].HW_TL_mg_per_mm.min() >
                                           ep[ep.group == 'Control'].HW_TL_mg_per_mm.max()),
            HW_BW_complete_separation=bool(ep[ep.group == 'Hypertrophy'].HW_BW_mg_per_g.min() >
                                           ep[ep.group == 'Control'].HW_BW_mg_per_g.max()),
            n_withingroup_tests=len(wg), n_withingroup_exercise_p_lt_05=int((wg.p_exact_exercise < 0.05).sum()),
            min_BH_exercise=float(wg.BH_exercise_all.min()),
            min_exact_p_n6=float(2 / 720))
# HW rounding sensitivity (HW recorded to 0.01 g): jitter true HW uniformly within ±0.005 g, recompute the
# within-exercise Spearman of the strongest within-group pairs; |rho| >= 0.886 is needed for exact p < 0.05 (n = 6)
srng = np.random.default_rng(SEED + 1)
sens = {}
for (wk, ft) in [(6, 'HR'), (6, 'log_rMSSD')]:
    xv = X_week(wk)[ei, FE.index(ft)]
    rhos = []
    for _ in range(10000):
        hw = ep.HW_mg.values[ei] + srng.uniform(-5, 5, len(ei))
        rhos.append(stats.spearmanr(xv, hw / ep.TL_mm.values[ei]).statistic)
    rhos = np.array(rhos)
    sens[f'W{wk}_{ft}'] = dict(rho_median=float(np.median(rhos)), rho_p5=float(np.percentile(rhos, 5)),
                               rho_p95=float(np.percentile(rhos, 95)),
                               frac_abs_rho_ge_0886=float(np.mean(np.abs(rhos) >= 0.886 - 1e-9)))
summ['HW_rounding_sensitivity_withinExercise_HW_TL'] = sens
json.dump(summ, open(ML2 / 'S13_endpoint_key_numbers.json', 'w'), indent=1)
print(summ)

# ------------------------------------------------------------------ figure
pr = pd.DataFrame(preds)
fig = plt.figure(figsize=(17, 11.5))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.32)
ax = fig.add_subplot(gs[0, :2])
x = np.arange(7)
for tcol, ls, mk in [('HW_TL_mg_per_mm', '-', 'o'), ('HW_BW_mg_per_g', '--', 's')]:
    d = res[res.target == tcol]
    nm = TARGETS[tcol].split(' ')[0]
    ax.plot(x, d.ECG_R2, ls, marker=mk, color=WINE, lw=2, label=f'ECG only → {nm}')
    ax.plot(x, d.ECGplusGroup_R2, ls, marker=mk, color=GREY, lw=1.5, label=f'ECG + group → {nm}')
    ax.axhline(d.group_R2.iloc[0], color=C_EX, ls=ls, lw=1.8, label=f'group only → {nm} (R² {d.group_R2.iloc[0]:.2f})')
    if tcol.startswith('HW_TL'):
        for xi, (r_, p_) in enumerate(zip(d.ECG_R2, d.ECG_perm_p_R2)):
            ax.text(xi + 0.12, r_ + 0.06, f'p={p_:.3f}', fontsize=8.5, color=WINE, ha='left', fontweight='bold')
ax.axhline(1 - (10 / 9) ** 2, color='k', ls=':', lw=1)
ax.text(6.45, 1 - (10 / 9) ** 2, 'intercept-only\nLOMO R²', fontsize=8, va='center')
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(WKL); ax.set_xlim(-0.3, 7.0)
ax.set_ylabel('Leave-one-mouse-out predictive R²'); ax.set_xlabel('ECG session used as predictor (endpoint always Week 6); p labels = HW/TL ECG-only model', fontsize=10)
ax.set_title('A. Predicting the Week-6 cardiac-growth endpoint from each week\'s ECG (nested LOMO ridge; p = endpoint-permutation)', fontsize=11.5)
ax.legend(fontsize=8.5, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.13))
lo = min(res.ECG_R2.min(), res.ECGplusGroup_R2.min(), 1 - (10 / 9) ** 2) - 0.25
ax.set_ylim(lo, 1.05)
# B: predicted vs observed, W6, HW/TL
ax = fig.add_subplot(gs[0, 2])
d = pr[(pr.target == 'HW_TL_mg_per_mm') & (pr.week == 'W6')]
for _, r_ in d.iterrows():
    col = C_CTRL if r_.group == 'Control' else C_EX
    ax.scatter(r_.observed, r_.pred_ECG, color=col, s=45, zorder=3)
    ax.scatter(r_.observed, r_.pred_group, facecolor='white', edgecolor=col, s=45, zorder=2, marker='s')
    ax.text(r_.observed + 0.02, r_.pred_ECG, str(int(r_.mouse)), fontsize=8, color=GREY)
lim = [7.0, 9.6]
ax.plot(lim, lim, color=GREY, ls=':', lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
rw6 = res[(res.target == 'HW_TL_mg_per_mm') & (res.week == 'W6')].iloc[0]
ax.set_xlabel('Observed HW/TL (mg/mm)'); ax.set_ylabel('LOMO-predicted HW/TL (mg/mm)')
ax.set_title(f'B. W6 ECG (●) vs group only (□)\nECG R² {rw6.ECG_R2:.2f}; group R² {rw6.group_R2:.2f}', fontsize=11)
# C: within-exercise heatmap of rho (HW/TL)
ax = fig.add_subplot(gs[1, :2])
h = wg[wg.target == 'HW_TL_mg_per_mm'].pivot(index='feature', columns='week', values='rho_exercise_n6').loc[FE, WKL]
hp = wg[wg.target == 'HW_TL_mg_per_mm'].pivot(index='feature', columns='week', values='p_exact_exercise').loc[FE, WKL]
im = ax.imshow(h.values, cmap='RdBu_r', norm=TwoSlopeNorm(0, -1, 1), aspect='auto')
for i in range(h.shape[0]):
    for j in range(h.shape[1]):
        ax.text(j, i, f'{h.values[i, j]:.2f}\np={hp.values[i, j]:.3f}', ha='center', va='center', fontsize=8.5,
                color='white' if abs(h.values[i, j]) > 0.7 else 'black')
ax.set_xticks(range(7)); ax.set_xticklabels(['Base (abs)'] + WKL[1:])
ax.set_yticks(range(len(FE))); ax.set_yticklabels([FLAB[f] for f in FE])
fig.colorbar(im, ax=ax, shrink=0.85).set_label('Spearman ρ with HW/TL')
ax.set_title('C. Within the Exercise-trained group only (n = 6, exploratory): exact Spearman ρ of ECG with HW/TL', fontsize=11.5)
# D: scatter HR change W6 vs HW/TL, by group
ax = fig.add_subplot(gs[1, 2])
y = ep.HW_TL_mg_per_mm.values
xh = mw_vec(mw, 6, 'HR_delta')
for m in MICE:
    col = C_CTRL if ISC[m] else C_EX
    ax.scatter(xh[m], y[m], color=col, s=45, zorder=3)
    ax.text(xh[m] + 6, y[m], str(m), fontsize=8, color=GREY)
r6 = wg[(wg.target == 'HW_TL_mg_per_mm') & (wg.week == 'W6') & (wg.feature == 'HR')].iloc[0]
ax.set_xlabel('ΔHR at W6 (bpm, from own baseline)'); ax.set_ylabel('HW/TL at Week 6 (mg/mm)')
ax.set_title(f'D. ΔHR(W6) vs HW/TL\nwithin Exercise ρ = {r6.rho_exercise_n6:.2f} (exact p = {r6.p_exact_exercise:.3f})', fontsize=11)
ax.scatter([], [], color=C_CTRL, label='Control (sedentary)'); ax.scatter([], [], color=C_EX, label='Exercise-trained')
ax.legend(fontsize=8.5, frameon=False, loc='upper right')
savefig(fig, 'S13_endpoint_prediction')
print('done')
