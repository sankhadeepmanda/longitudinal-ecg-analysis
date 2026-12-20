# PLAIN-ENGLISH SUMMARY: EXPLORATORY ML (clearly labelled): HR-independent feature sets, calibration, learning curves, per-mouse time to divergence, limits of n = 10.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 19: clearly labelled EXPLORATORY machine-learning analyses, plus calibration, learning curves and
an explicit statement of what n = 10 mice can and cannot support.

Plain-English purpose
---------------------
The pre-specified (primary) classifier stays exactly as it was: L2 logistic regression, 13 change-from-baseline
features, leave-one-mouse-out (LOMO), exact whole-pipeline permutation test. It is refitted here only to check
that it reproduces the saved predictions. Everything else in this script is exploratory and must be read as
hypothesis-generating:
  E1  "HR-independent variability": CV and log normalised rMSSD (rMSSD divided by the mean RR interval), i.e.
      beat-to-beat variability expressed relative to the heart rate, so a pure rate change cannot drive it.
  E2  "Non-rate ECG": RR-corrected PR, QRS, QT, ST, QT dispersion and week-normalised R and S-R amplitudes.
  E3  "HR only": the change in heart rate alone (shows how much of the signal is just rate).
  E4  the primary model at Week 5 with the two atypical mice (6, 7) left out, as a sensitivity analysis.
  T   per-mouse time to divergence: the first week from which a mouse stays outside the range of the control
      mice (for controls: outside the range of the OTHER three controls, which shows the false-alarm rate).
  C   calibration of the held-out probabilities (Brier score, log loss, calibration-in-the-large), with an exact
      permutation p for the Brier score.
  L   learning curves: balanced accuracy when the model is trained on fewer mice (4..9), compared with the same
      curve under random relabelling (chance band).

Inputs (read only): 03_Cleaned_Data/mouse_week_long.csv, 03_Cleaned_Data/recordings_clean.csv,
                    05_Machine_Learning/ml_per_mouse_predictions.csv (primary predictions, for the check)
Outputs: 14_ML_Exploratory/*.csv, key_numbers.json; 07_Graphs_and_Figures/S19_*.png/.svg
Run: python scripts/stage19_ml_exploratory.py      (about 2-4 minutes on 16 cores)
"""
import itertools
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings('ignore')
ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))
DATA = ROOT / '03_Cleaned_Data'
OUT = ROOT / '14_ML_Exploratory'
FIG = ROOT / '07_Graphs_and_Figures'
OUT.mkdir(exist_ok=True)
SEED = 20261203
N_JOBS = int(os.environ.get('MTP_JOBS', 16))
CONTROLS = [3, 4, 7, 8]
MICE = list(range(10))
Y = np.array([0 if m in CONTROLS else 1 for m in MICE])          # 1 = exercise-trained
WKL = ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']
C_CTRL, C_EX, GREY, WINE = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
KEY = {}

PRIMARY = ['HR', 'log_HRV', 'CV', 'log_rMSSD', 'pNN50', 'PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'QTc', 'ST_RRcorr',
           'QT_dispersion', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
SETS = {'Primary (13 features, pre-specified)': PRIMARY,
        'E1 HR-independent variability (CV, log nrMSSD)': ['CV', 'log_nrMSSD'],
        'E2 Non-rate ECG (RR-corrected intervals, dispersion, amplitudes)':
            ['PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'ST_RRcorr', 'QT_dispersion', 'R_amplitude_weeknorm',
             'SR_amplitude_weeknorm'],
        'E3 HR only': ['HR']}
SHORT = {k: k.split(' ')[0] for k in SETS}
SHORT['Primary (13 features, pre-specified)'] = 'Primary'


def savefig(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ data: mouse-week medians, change from baseline
mw = pd.read_csv(DATA / 'mouse_week_long.csv').sort_values(['week', 'mouse'])
rec = pd.read_csv(DATA / 'recordings_clean.csv', low_memory=False)
# normalised rMSSD: beat-to-beat variability as a percentage of the mean RR interval of that segment
rec['log_nrMSSD'] = np.log(100 * rec.rMSSD / rec.RR)
nr = rec.groupby(['mouse', 'week']).log_nrMSSD.median().rename('log_nrMSSD_median').reset_index()
mw = mw.merge(nr, on=['mouse', 'week'])
base = mw[mw.week == 0].set_index('mouse').log_nrMSSD_median
mw['log_nrMSSD_delta'] = mw.log_nrMSSD_median - mw.mouse.map(base)


def X_of(week, feats, kind='delta', mice=MICE):
    d = mw[mw.week == week].set_index('mouse').loc[mice]
    suf = '_median' if (kind == 'abs' or week == 0) else '_delta'
    return d[[f + suf for f in feats]].values.astype(float)


# ------------------------------------------------------------------ the fixed primary pipeline (unchanged)
def model():
    return Pipeline([('scale', StandardScaler()),
                     ('clf', LogisticRegression(C=1.0, l1_ratio=0, class_weight='balanced', max_iter=5000,
                                                solver='lbfgs'))])


def lomo(X, y):
    """Leave-one-mouse-out: fit on all mice but one (scaling fitted inside the fold), predict the left-out mouse."""
    n = len(y)
    s = np.zeros(n)
    for i in range(n):
        tr = np.array([j for j in range(n) if j != i])
        s[i] = model().fit(X[tr], y[tr]).predict_proba(X[i:i + 1])[0, 1]
    return s


def ba(y, s):
    pred = (s >= 0.5).astype(int)
    return 0.5 * (np.mean(pred[y == 1] == 1) + np.mean(pred[y == 0] == 0))


def auc(y, s):
    return roc_auc_score(y, s)


def labellings(n, n_ctrl):
    L = []
    for c in itertools.combinations(range(n), n_ctrl):
        y = np.ones(n, int)
        y[list(c)] = 0
        L.append(y)
    return np.array(L)


def perm_test(X, y):
    """Exact whole-pipeline permutation: rerun LOMO for every relabelling with the same group sizes."""
    L = labellings(len(y), int((y == 0).sum()))
    def one(yy):
        sc = lomo(X, yy)
        return ba(yy, sc), auc(yy, sc)
    res = Parallel(n_jobs=N_JOBS)(delayed(one)(yy) for yy in L)
    res = np.array(res)
    s = lomo(X, y)
    b0, a0 = ba(y, s), auc(y, s)
    return dict(BA=b0, AUC=a0, p_BA=float(np.mean(res[:, 0] >= b0 - 1e-12)),
                p_AUC=float(np.mean(res[:, 1] >= a0 - 1e-12)), n_relabellings=len(L),
                null_BA_95=float(np.percentile(res[:, 0], 95))), s, res


# ------------------------------------------------------------------ 0. reproduce the saved primary predictions
saved = pd.read_csv(ROOT / '05_Machine_Learning' / 'ml_per_mouse_predictions.csv')
chk = []
for w in range(1, 7):
    s = lomo(X_of(w, PRIMARY), Y)
    sv = saved[(saved.level == 'mouse') & (saved.model == 'LR') & (saved.feature_set == 'A') & (saved.week == w)] \
        .sort_values('mouse').score.values
    chk.append(float(np.max(np.abs(s - sv))))
KEY['primary_reproduced_max_abs_prob_diff'] = max(chk)

# ------------------------------------------------------------------ E1-E3 (and the primary for comparison)
rows, SCORES, NULLS = [], {}, {}
for name, feats in SETS.items():
    for w in range(1, 7):
        r, s, null = perm_test(X_of(w, feats), Y)
        SCORES[(name, w)] = s
        NULLS[(name, w)] = null
        r.update(set=name, week=WKL[w], n_features=len(feats), features=', '.join(feats),
                 status='pre-specified primary' if name.startswith('Primary') else 'exploratory')
        rows.append(r)
exp = pd.DataFrame(rows)[['status', 'set', 'week', 'n_features', 'BA', 'p_BA', 'AUC', 'p_AUC', 'null_BA_95',
                          'n_relabellings', 'features']]
exp.to_csv(OUT / 'S19_feature_set_comparison.csv', index=False)
KEY['n_exploratory_configs'] = int((exp.status == 'exploratory').sum())
KEY['n_exploratory_p_BA_lt_05'] = int(((exp.status == 'exploratory') & (exp.p_BA < 0.05)).sum())
KEY['n_exploratory_p_AUC_lt_05'] = int(((exp.status == 'exploratory') & (exp.p_AUC < 0.05)).sum())

fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
cols = {SHORT[k]: c for k, c in zip(SETS, [WINE, '#3F6E8C', '#8A7A5B', C_EX])}
for ax, metric in zip(axs, ['BA', 'AUC']):
    for name in SETS:
        s = exp[exp.set == name]
        ax.plot(range(1, 7), s[metric], marker='o', lw=2.6 if name.startswith('Primary') else 1.6,
                color=cols[SHORT[name]], label=name, ls='-' if name.startswith('Primary') else '--')
        for x, (_, r_) in zip(range(1, 7), s.iterrows()):
            if r_[f'p_{metric}'] < 0.05:
                ax.scatter(x, r_[metric], s=140, facecolors='none', edgecolors='k', lw=1.2, zorder=4)
    ax.axhline(0.5, color=GREY, lw=.8, ls=':')
    ax.set_xticks(range(1, 7)); ax.set_xticklabels(WKL[1:]); ax.set_ylim(0, 1.05)
    ax.set_ylabel('Balanced accuracy' if metric == 'BA' else 'ROC-AUC')
    ax.set_title(f'LOMO {metric} by week (ringed: exact permutation p < 0.05)', fontsize=11)
axs[0].legend(fontsize=8, frameon=False, loc='lower left')
fig.suptitle('Exploratory feature sets versus the pre-specified primary model (no multiplicity correction)', y=1.02)
fig.tight_layout()
savefig(fig, 'S19_feature_set_comparison')

# ------------------------------------------------------------------ E4: primary W5 without the atypical mice
e4 = []
for lab_, drop in (('All 10 mice (primary)', []), ('Without mouse 6', [6]), ('Without mouse 7', [7]),
                   ('Without mice 6 and 7', [6, 7])):
    keep = [m for m in MICE if m not in drop]
    y = Y[keep]
    r, s, _ = perm_test(X_of(5, PRIMARY, mice=keep), y)
    r.update(scenario=lab_, min_possible_p=1 / r['n_relabellings'])
    e4.append(r)
e4 = pd.DataFrame(e4)[['scenario', 'BA', 'p_BA', 'AUC', 'p_AUC', 'n_relabellings', 'min_possible_p']]
e4.to_csv(OUT / 'S19_primary_W5_without_mice_6_7.csv', index=False)

# ------------------------------------------------------------------ T: per-mouse time to divergence
def beyond(v, ref, direction):
    return v < ref.min() if direction == 'lower' else v > ref.max()


td_rows = []
for f, direction, lab_ in (('HR', 'lower', 'ΔHR below every control'),
                           ('log_HRV', 'higher', 'Δlog HRV above every control')):
    D = mw[mw.week > 0].pivot(index='mouse', columns='week', values=f'{f}_delta')
    for m in MICE:
        ref_ids = [c for c in CONTROLS if c != m]
        flags = [bool(beyond(D.loc[m, w], D.loc[ref_ids, w].values, direction)) for w in range(1, 7)]
        first_sust = next((w for w in range(1, 7) if all(flags[w - 1:])), None)
        td_rows.append(dict(criterion=lab_, mouse=m, group='Control (sedentary)' if m in CONTROLS else 'Exercise-trained',
                            reference=f'{len(ref_ids)} controls', **{WKL[w]: flags[w - 1] for w in range(1, 7)},
                            weeks_beyond=int(sum(flags)),
                            sustained_from=WKL[first_sust] if first_sust else 'never',
                            chance_per_week=1 / (len(ref_ids) + 1)))
td = pd.DataFrame(td_rows)
td.to_csv(OUT / 'S19_time_to_divergence_per_mouse.csv', index=False)
KEY['time_to_divergence'] = td[['criterion', 'mouse', 'group', 'sustained_from', 'weeks_beyond']].to_dict('records')

# primary-model held-out probability per mouse and week (first week from which P > 0.5 for every later week)
pp = pd.DataFrame({WKL[w]: SCORES[('Primary (13 features, pre-specified)', w)] for w in range(1, 7)}, index=MICE)
pp.insert(0, 'group', ['Control (sedentary)' if m in CONTROLS else 'Exercise-trained' for m in MICE])
pp.to_csv(OUT / 'S19_primary_heldout_probabilities.csv', index_label='mouse')

# ------------------------------------------------------------------ C: calibration
def brier(y, s):
    return float(np.mean((s - y) ** 2))


def logloss(y, s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


cal_rows = []
L210 = labellings(10, 4)
for name, kind, feats in (('Primary (13 features, pre-specified)', 'delta', PRIMARY),
                          ('Post hoc absolute values (set B)', 'abs', PRIMARY)):
    for w in range(1, 7):
        X = X_of(w, feats, kind)
        s = lomo(X, Y)
        nb = np.array(Parallel(n_jobs=N_JOBS)(delayed(lambda yy: brier(yy, lomo(X, yy)))(yy) for yy in L210))
        b = brier(Y, s)
        cal_rows.append(dict(model=name, week=WKL[w], brier=b, brier_reference_base_rate=float(np.mean((0.6 - Y) ** 2)),
                             p_brier_exact=float(np.mean(nb <= b + 1e-12)), log_loss=logloss(Y, s),
                             mean_pred_exercised=float(s[Y == 1].mean()), mean_pred_control=float(s[Y == 0].mean()),
                             calibration_in_the_large=float(s.mean() - Y.mean()),
                             n_confident_wrong=int(np.sum(((s > 0.8) & (Y == 0)) | ((s < 0.2) & (Y == 1))))))
        SCORES[(name, w, 'cal')] = s
cal = pd.DataFrame(cal_rows)
cal.to_csv(OUT / 'S19_calibration.csv', index=False)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
rng = np.random.default_rng(SEED)
for ax, name in zip(axs, ['Primary (13 features, pre-specified)', 'Post hoc absolute values (set B)']):
    s = SCORES[(name, 5, 'cal')]
    jit = rng.uniform(-.04, .04, 10)
    for m in MICE:
        ax.scatter(s[m], Y[m] + jit[m], color=C_EX if Y[m] else C_CTRL, s=60, edgecolor='k', lw=.5, zorder=3)
        ax.text(s[m] + .015, Y[m] + jit[m], str(m), fontsize=8, va='center')
    ax.plot([0, 1], [0, 1], color=GREY, ls=':', lw=1)
    r_ = cal[(cal.model == name) & (cal.week == 'W5')].iloc[0]
    ax.set_title(f'{name.split(" (")[0]}, Week 5\nBrier {r_.brier:.3f} (base-rate reference {r_.brier_reference_base_rate:.2f}; '
                 f'perm. p = {r_.p_brier_exact:.3f})', fontsize=10.5)
    ax.set_xlabel('Held-out predicted P(exercise-trained)'); ax.set_xlim(-0.03, 1.03)
axs[0].set_yticks([0, 1]); axs[0].set_yticklabels(['Control (sedentary)', 'Exercise-trained'])
axs[0].set_ylabel('True group')
fig.suptitle('Calibration of held-out probabilities (10 points: a reliability curve cannot be estimated)', y=1.03)
fig.tight_layout()
savefig(fig, 'S19_calibration_W5')

# ------------------------------------------------------------------ L: learning curves
def lc_point(X, y, k, draws, seed):
    """Mean LOMO balanced accuracy when each training fold is a random subset of k of the 9 remaining mice
    (at least one mouse of each group)."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        s = np.zeros(10)
        for i in range(10):
            pool = [j for j in range(10) if j != i]
            while True:
                tr = np.array(r.choice(pool, k, replace=False))
                if len(set(y[tr])) == 2:
                    break
            s[i] = model().fit(X[tr], y[tr]).predict_proba(X[i:i + 1])[0, 1]
        out.append(ba(y, s))
    return float(np.mean(out))


lc_rows = []
for name, kind in (('Primary (13 features, pre-specified)', 'delta'), ('Post hoc absolute values (set B)', 'abs')):
    X = X_of(5, PRIMARY, kind)
    for k in range(4, 10):
        draws = 1 if k == 9 else 40
        obs = lc_point(X, Y, k, draws, SEED + k)
        null = Parallel(n_jobs=N_JOBS)(delayed(lc_point)(X, yy, k, 1 if k == 9 else 5, SEED + 1000 * k + i)
                                       for i, yy in enumerate(L210))
        lc_rows.append(dict(model=name, week='W5', n_train=k, BA_mean=obs, null_BA_mean=float(np.mean(null)),
                            null_BA_95=float(np.percentile(null, 95))))
lc = pd.DataFrame(lc_rows)
lc.to_csv(OUT / 'S19_learning_curve_W5.csv', index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for name, c in (('Primary (13 features, pre-specified)', WINE), ('Post hoc absolute values (set B)', C_EX)):
    s = lc[lc.model == name]
    ax.plot(s.n_train, s.BA_mean, marker='o', color=c, lw=2.2, label=name)
    ax.fill_between(s.n_train, s.null_BA_mean, s.null_BA_95, color=c, alpha=.12)
ax.axhline(0.5, color=GREY, ls=':', lw=.8)
ax.set_xlabel('Number of training mice per fold'); ax.set_ylabel('LOMO balanced accuracy (Week 5)')
ax.set_ylim(0.2, 1.02); ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.set_title('Learning curve (shaded: chance mean to 95th percentile under relabelling)', fontsize=11)
savefig(fig, 'S19_learning_curve_W5')

# ------------------------------------------------------------------ what n = 10 can support (computed facts)
bas = sorted({round(0.5 * (tp / 6 + tn / 4), 10) for tp in range(7) for tn in range(5)})  # 4 vs 6: BA moves in coarse steps
lo8, hi8 = proportion_confint(8, 10, method='wilson')
prim = exp[exp.set.str.startswith('Primary')]
KEY['n10'] = dict(possible_BA_values=[round(b, 4) for b in bas], n_possible_BA_values=len(bas),
                  min_exact_p=1 / 210, wilson_ci_8_of_10=[lo8, hi8],
                  primary_null_BA_95_by_week={r_.week: r_.null_BA_95 for _, r_ in prim.iterrows()},
                  primary_BA_by_week={r_.week: r_.BA for _, r_ in prim.iterrows()},
                  primary_p_BA_by_week={r_.week: r_.p_BA for _, r_ in prim.iterrows()})
KEY['E4'] = e4.to_dict('records')
KEY['calibration_W5'] = cal[cal.week == 'W5'].to_dict('records')
KEY['learning_curve'] = lc.to_dict('records')
json.dump(KEY, open(OUT / 'key_numbers.json', 'w'), indent=1, default=float)
print('stage19 done; primary reproduced (max |dP|) =', KEY['primary_reproduced_max_abs_prob_diff'])
