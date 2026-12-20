# PLAIN-ENGLISH SUMMARY: MACHINE LEARNING. Leave-one-mouse-out classifiers (logistic regression primary, SVM and random forest secondary); significance by re-running the whole pipeline for all 210 label assignments. Slow (~45 min+). Fixed seeds.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stages 5-6: supervised ML (verified labels only) and earliest prediction week.

Design (fixed a priori, written before results were examined):
  * Ground truth: Control = mice 3, 4, 7, 8 ; Hypertrophy (positive class) = 0, 1, 2, 5, 6, 9.
  * Separate models per time point (Baseline, W1..W6).
  * Feature sets: A = change from own baseline (mouse-week median - baseline median) [PRIMARY];
    B = absolute mouse-week median; C = cumulative mean change over weeks 1..w.
    Baseline: all sets reduce to absolute baseline medians (negative control).
  * 13 pre-specified features (see FEATS).
  * Models (fixed hyper-parameters): LR-L2 C=1 balanced [PRIMARY]; linear SVM C=1 balanced (decision
    function); RF 500 trees, max_depth=3, balanced, seed 0 [exploratory].
  * Validation: leave-one-mouse-out (10 folds); StandardScaler inside a Pipeline fitted on the 9 training mice.
  * Secondary: recording-level LOMO (train on recordings of 9 mice, features = recording - own baseline median,
    equal weight per mouse and per class), held-out mouse probability = mean over its recordings.
  * Inference: exact permutation over all C(10,4)=210 label assignments, entire LOMO pipeline re-run each time.
  * Stage 6 rule: earliest week w>=1 where primary (LR, set A, mouse-level LOMO) has exact permutation
    p(BA) < 0.05 AND p(BA) < 0.05 at every later week.

Run:  .venv/bin/python scripts/stage5_6_ml.py [--reuse-perm]
"""
import os
import sys
import json
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

warnings.filterwarnings('ignore')
ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
OUT = os.path.join(ROOT, '05_Machine_Learning')
FIG = os.path.join(ROOT, '07_Graphs_and_Figures')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
REUSE = '--reuse-perm' in sys.argv
N_JOBS = 16
T0 = time.time()

CTL, HYP, GREY, WINE, INK = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B', '#2B2D42'
MCOL = {'LR': WINE, 'SVM': '#3F6E8C', 'RF': '#8A7A5B', 'LR-rec': WINE, 'SVM-rec': '#3F6E8C', 'RF-rec': '#8A7A5B'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 200, 'figure.facecolor': 'white',
                     'axes.facecolor': 'white'})
WKL = ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']
WEEKS = list(range(7))

FEATS = ['HR', 'log_HRV', 'CV', 'log_rMSSD', 'pNN50', 'PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'QTc', 'ST_RRcorr',
         'QT_dispersion', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
FLAB = {'HR': 'HR', 'log_HRV': 'log HRV', 'CV': 'CV', 'log_rMSSD': 'log rMSSD', 'pNN50': 'pNN6',
        'PR_RRcorr': 'PR (RR-corr)', 'QRS_RRcorr': 'QRS (RR-corr)', 'QT_RRcorr': 'QT (RR-corr)', 'QTc': 'QTc',
        'ST_RRcorr': 'ST (RR-corr)', 'QT_dispersion': 'QT dispersion', 'R_amplitude_weeknorm': 'R amp (wk-norm)',
        'SR_amplitude_weeknorm': 'S-R amp (wk-norm)'}
CONTROL = [3, 4, 7, 8]
HYPER = [0, 1, 2, 5, 6, 9]
MICE = list(range(10))
Y = np.array([0 if m in CONTROL else 1 for m in MICE])  # 1 = Hypertrophy (positive)
PERMS = []
for ctl in itertools.combinations(MICE, 4):
    PERMS.append(np.array([0 if m in ctl else 1 for m in MICE]))
PERMS = np.array(PERMS)
OBS_IDX = int(np.where((PERMS == Y).all(1))[0][0])
assert len(PERMS) == 210
SETS = ['A', 'B', 'C']
SETNAME = {'A': 'A: change from baseline', 'B': 'B: absolute', 'C': 'C: cumulative mean change',
           'Base': 'Baseline absolute (A=B=C)'}
MODELS = ['LR', 'SVM', 'RF']
N_BOOT = 2000
N_FI_PERM = 500

# ------------------------------------------------------------------ data
mw = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'mouse_week_long.csv')).sort_values(['week', 'mouse'])
rec = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'recordings_clean.csv'))
assert (mw.groupby('mouse').group.first().map({'Control': 0, 'Hypertrophy': 1}).values == Y).all()
assert (rec.groupby('mouse').group.first().map({'Control': 0, 'Hypertrophy': 1}).values == Y).all()


def mat(week, suffix):
    d = mw[mw.week == week].set_index('mouse').loc[MICE]
    return d[[f + suffix for f in FEATS]].values.astype(float)


# configs: key -> (week, set label, X 10x13)
CONFIGS = {}
CONFIGS[(0, 'Base')] = mat(0, '_median')
for w in range(1, 7):
    CONFIGS[(w, 'A')] = mat(w, '_delta')
    CONFIGS[(w, 'B')] = mat(w, '_median')
    CONFIGS[(w, 'C')] = np.mean([mat(k, '_delta') for k in range(1, w + 1)], axis=0)
CKEYS = list(CONFIGS.keys())

# recording-level matrices: per week, list of (mouse, X_rec)
base_med = rec[rec.week == 0].groupby('mouse')[FEATS].median().loc[MICE]
# sanity: equals mouse_week_long baseline medians
assert np.allclose(base_med.values, mat(0, '_median'))
REC = {}
for w in WEEKS:
    blocks = []
    for m in MICE:
        x = rec[(rec.week == w) & (rec.mouse == m)][FEATS].values.astype(float)
        if w > 0:
            x = x - base_med.loc[m].values  # own-baseline centring (label-free)
        blocks.append(x)
    REC[w] = blocks


# ------------------------------------------------------------------ models
def make_model(name, seed=0, weighted=False):
    cw = None if weighted else 'balanced'
    if name == 'LR':
        clf = LogisticRegression(C=1.0, l1_ratio=0, class_weight=cw, max_iter=5000, solver='lbfgs')
    elif name == 'SVM':
        clf = SVC(kernel='linear', C=1.0, class_weight=cw)
    elif name == 'RF':
        clf = RandomForestClassifier(n_estimators=500, max_depth=3, class_weight=cw, random_state=seed, n_jobs=1)
    return Pipeline([('scale', StandardScaler()), ('clf', clf)])


def score_of(pipe, name, X):
    if name == 'SVM':
        return pipe.decision_function(X)
    return pipe.predict_proba(X)[:, 1]


THR = {'LR': 0.5, 'RF': 0.5, 'SVM': 0.0}


def lomo_mouse(X, y, name, seed=0, keep=False):
    s = np.zeros(10)
    fitted = []
    for i in MICE:
        tr = np.array([j for j in MICE if j != i])
        p = make_model(name, seed).fit(X[tr], y[tr])
        s[i] = score_of(p, name, X[i:i + 1])[0]
        if keep:
            fitted.append(p)
    return (s, fitted) if keep else s


def lomo_rec(blocks, y, name, seed=0, keep=False):
    """Recording-level LOMO; returns mouse-level aggregated score (mean of recording scores)."""
    s = np.zeros(10)
    rec_correct = np.zeros(10)
    fitted = []
    for i in MICE:
        tr = [j for j in MICE if j != i]
        Xtr = np.vstack([blocks[j] for j in tr])
        ytr = np.concatenate([np.full(len(blocks[j]), y[j]) for j in tr])
        ncls = {c: sum(1 for j in tr if y[j] == c) for c in (0, 1)}
        wtr = np.concatenate([np.full(len(blocks[j]), 1.0 / (len(blocks[j]) * ncls[y[j]])) for j in tr])
        wtr = wtr * len(wtr) / wtr.sum()
        p = make_model(name, seed, weighted=True).fit(Xtr, ytr, clf__sample_weight=wtr)
        r = score_of(p, name, blocks[i])
        s[i] = r.mean()
        rec_correct[i] = np.mean((r >= THR[name]).astype(int) == y[i])
        if keep:
            fitted.append(p)
    return (s, rec_correct) if keep else s


def ba_auc(y, s, thr):
    pred = (s >= thr).astype(int) if thr != 0.0 else (s > 0).astype(int)
    sens = np.mean(pred[y == 1] == 1)
    spec = np.mean(pred[y == 0] == 0)
    return 0.5 * (sens + spec), roc_auc_score(y, s)


def pred_of(s, name):
    return (s > 0).astype(int) if name == 'SVM' else (s >= 0.5).astype(int)


def metrics(y, s, name):
    pred = pred_of(s, name)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if (tp and not np.isnan(prec)) else 0.0
    acc = (tp + tn) / 10
    lo, hi = proportion_confint(tp + tn, 10, alpha=0.05, method='wilson')
    return dict(accuracy=acc, acc_wilson_lo=lo, acc_wilson_hi=hi, balanced_accuracy=0.5 * (sens + spec),
                sensitivity=sens, specificity=spec, precision=prec, F1=f1, AUC=roc_auc_score(y, s),
                TP=tp, FN=fn, TN=tn, FP=fp)


def boot_ci(y, s, name, seed=12345):
    rng = np.random.default_rng(seed)
    pred = pred_of(s, name)
    bas, aucs = [], []
    while len(bas) < N_BOOT:
        idx = rng.integers(0, 10, 10)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        pp = pred[idx]; ss = s[idx]
        bas.append(0.5 * (np.mean(pp[yy == 1] == 1) + np.mean(pp[yy == 0] == 0)))
        aucs.append(roc_auc_score(yy, ss))
    return np.percentile(bas, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5])


# ------------------------------------------------------------------ permutation nulls
def perm_task(kind, key, name, idxs):
    out = []
    for k in idxs:
        yp = PERMS[k]
        if kind == 'mouse':
            s = lomo_mouse(CONFIGS[key], yp, name)
        else:
            s = lomo_rec(REC[key[0]], yp, name)
        b, a = ba_auc(yp, s, THR[name])
        out.append((kind, key[0], key[1], name, k, b, a))
    return out


null_path = os.path.join(OUT, 'ml_permutation_null_distributions.csv')
if REUSE and os.path.exists(null_path):
    NULL = pd.read_csv(null_path)
    print('reusing permutation nulls')
else:
    tasks = []
    chunks = [list(range(i, min(i + 30, 210))) for i in range(0, 210, 30)]
    for key in CKEYS:
        for name in MODELS:
            for ch in chunks:
                tasks.append(('mouse', key, name, ch))
    for w in WEEKS:
        for name in MODELS:
            for ch in chunks:
                tasks.append(('rec', (w, 'Base' if w == 0 else 'A'), name, ch))
    # RF tasks are slowest; schedule first
    tasks.sort(key=lambda t: (t[2] != 'RF', t[0] != 'rec'))
    print(f'{len(tasks)} permutation tasks')
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(perm_task)(*t) for t in tasks)
    NULL = pd.DataFrame([r for rr in res for r in rr],
                        columns=['level', 'week', 'feature_set', 'model', 'perm_index', 'BA', 'AUC'])
    NULL['is_observed_labels'] = NULL.perm_index == OBS_IDX
    NULL.to_csv(null_path, index=False)
print(f'perms done {time.time() - T0:.0f}s')

# ------------------------------------------------------------------ observed runs
rows, pm_rows, coef_rows = [], [], []
FOLD = {}  # (level, week, set, model) -> fitted list
SCORES = {}
for key in CKEYS:
    X = CONFIGS[key]
    for name in MODELS:
        s, fitted = lomo_mouse(X, Y, name, keep=True)
        FOLD[('mouse', key[0], key[1], name)] = fitted
        SCORES[('mouse', key[0], key[1], name)] = s
for w in WEEKS:
    fs = 'Base' if w == 0 else 'A'
    for name in MODELS:
        s, rc = lomo_rec(REC[w], Y, name, keep=True)
        SCORES[('rec', w, fs, name)] = s
        for m in MICE:
            pass
        SCORES[('rec_frac', w, fs, name)] = rc

for (lvl, w, fs, name), s in list(SCORES.items()):
    if lvl == 'rec_frac':
        continue
    met = metrics(Y, s, name)
    (bl, bh), (al, ah) = boot_ci(Y, s, name)
    nl = NULL[(NULL.level == lvl) & (NULL.week == w) & (NULL.feature_set == fs) & (NULL.model == name)]
    assert len(nl) == 210
    obs = nl[nl.perm_index == OBS_IDX].iloc[0]
    assert np.isclose(obs.BA, met['balanced_accuracy']) and np.isclose(obs.AUC, met['AUC'])
    p_ba = np.mean(nl.BA.values >= met['balanced_accuracy'] - 1e-9)
    p_auc = np.mean(nl.AUC.values >= met['AUC'] - 1e-9)
    rows.append(dict(level='mouse' if lvl == 'mouse' else 'recording', week=w, week_label=WKL[w], model=name,
                     feature_set=fs, **met, BA_boot_lo=bl, BA_boot_hi=bh, AUC_boot_lo=al, AUC_boot_hi=ah,
                     perm_p_BA=p_ba, perm_p_AUC=p_auc, null_BA_mean=nl.BA.mean(), null_AUC_mean=nl.AUC.mean()))
    pred = pred_of(s, name)
    for m in MICE:
        d = dict(level='mouse' if lvl == 'mouse' else 'recording', week=w, week_label=WKL[w], model=name,
                 feature_set=fs, mouse=m, true_group='Hypertrophy' if Y[m] else 'Control', true_label=int(Y[m]),
                 score=s[m], score_type='decision_function' if name == 'SVM' else 'P(hypertrophy)',
                 predicted_label=int(pred[m]), predicted_group='Hypertrophy' if pred[m] else 'Control',
                 correct=bool(pred[m] == Y[m]))
        if lvl == 'rec':
            d['frac_recordings_correct'] = SCORES[('rec_frac', w, fs, name)][m]
            d['n_recordings'] = len(REC[w][m])
        pm_rows.append(d)

perf = pd.DataFrame(rows)


def interp(r):
    if r.week == 0:
        return ('Negative control: near chance, as expected' if r.perm_p_BA >= 0.05 and r.perm_p_AUC >= 0.05
                else 'Negative control: UNEXPECTED significant baseline separation')
    if r.perm_p_BA < 0.05 and r.perm_p_AUC < 0.05:
        return 'Significant held-out discrimination (BA and AUC)'
    if r.perm_p_BA < 0.05:
        return 'Significant BA only (AUC n.s.)'
    if r.perm_p_AUC < 0.05:
        return 'Significant AUC only (BA n.s.)'
    if r.balanced_accuracy <= 0.5 and r.AUC <= 0.5:
        return 'No discrimination (at/below chance)'
    return 'Above-chance point estimate, not significant'


perf['interpretation'] = perf.apply(interp, axis=1)
lvl_order = {'mouse': 0, 'recording': 1}
perf = perf.sort_values(['level', 'week', 'feature_set', 'model'], key=lambda c: c.map(lvl_order) if c.name == 'level'
                        else (c.map({'LR': 0, 'SVM': 1, 'RF': 2}) if c.name == 'model' else c)).reset_index(drop=True)
# Holm across W1-W6 for the primary configuration (secondary multiplicity view)
prim_mask = (perf.level == 'mouse') & (perf.model == 'LR') & (perf.feature_set == 'A')
perf['holm_p_BA_primary_W1_6'] = np.nan
perf.loc[prim_mask, 'holm_p_BA_primary_W1_6'] = multipletests(perf.loc[prim_mask, 'perm_p_BA'], method='holm')[1]
perf.to_csv(os.path.join(OUT, 'ml_performance_by_week.csv'), index=False)
pm = pd.DataFrame(pm_rows)
pm.to_csv(os.path.join(OUT, 'ml_per_mouse_predictions.csv'), index=False)
pcols = ['level', 'week', 'week_label', 'model', 'feature_set', 'balanced_accuracy', 'AUC', 'perm_p_BA', 'perm_p_AUC',
         'null_BA_mean', 'null_AUC_mean', 'holm_p_BA_primary_W1_6']
perf[pcols].to_csv(os.path.join(OUT, 'ml_permutation_pvalues.csv'), index=False)
print(f'observed done {time.time() - T0:.0f}s')

# ------------------------------------------------------------------ RF seed stability (mouse-level)
def rf_seed(key, seed):
    s = lomo_mouse(CONFIGS[key], Y, 'RF', seed=seed)
    b, a = ba_auc(Y, s, 0.5)
    return key[0], key[1], seed, b, a


rs = Parallel(n_jobs=N_JOBS)(delayed(rf_seed)(k, sd) for k in CKEYS for sd in range(20))
rfstab = pd.DataFrame(rs, columns=['week', 'feature_set', 'seed', 'BA', 'AUC'])
rfstab_sum = rfstab.groupby(['week', 'feature_set']).agg(BA_mean=('BA', 'mean'), BA_sd=('BA', 'std'),
                                                          BA_min=('BA', 'min'), BA_max=('BA', 'max'),
                                                          AUC_mean=('AUC', 'mean'), AUC_sd=('AUC', 'std'),
                                                          AUC_min=('AUC', 'min'), AUC_max=('AUC', 'max')).reset_index()
rfstab_sum.to_csv(os.path.join(OUT, 'ml_rf_seed_stability.csv'), index=False)

# ------------------------------------------------------------------ feature importance
fi_rows = []
rng = np.random.default_rng(2026)
FI_PERMS = [rng.permutation(10) for _ in range(N_FI_PERM)]
for key in CKEYS:
    X = CONFIGS[key]
    w, fs = key
    # LR coefficients (standardized because scaler is in the pipeline)
    lr_f = FOLD[('mouse', w, fs, 'LR')]
    C = np.array([p.named_steps['clf'].coef_[0] for p in lr_f])
    full = make_model('LR').fit(X, Y).named_steps['clf'].coef_[0]
    rf_f = FOLD[('mouse', w, fs, 'RF')]
    IMP = np.array([p.named_steps['clf'].feature_importances_ for p in rf_f])
    # held-out permutation importance: each held-out mouse is scored by its own fold model with feature j
    # replaced by the value of a randomly permuted mouse; labels never used for the replacement.
    hp = {}
    for name, fl in (('LR', lr_f), ('RF', rf_f)):
        base_s = SCORES[('mouse', w, fs, name)]
        base_auc = roc_auc_score(Y, base_s)
        base_ba = ba_auc(Y, base_s, 0.5)[0]
        base_tp = np.mean(np.where(Y == 1, base_s, 1 - base_s))
        d_auc = np.zeros(len(FEATS)); d_ba = np.zeros(len(FEATS)); d_tp = np.zeros(len(FEATS))
        nf = len(FEATS)
        # T[i, j, k] = score of held-out mouse i (own fold model) with feature j taken from mouse k
        T = np.zeros((10, nf, 10))
        for i in MICE:
            Xr = np.repeat(X[i:i + 1], nf * 10, axis=0)
            for j in range(nf):
                Xr[j * 10:(j + 1) * 10, j] = X[:, j]
            T[i] = score_of(fl[i], name, Xr).reshape(nf, 10)
        for j in range(nf):
            aucs, bas, tps = [], [], []
            for pi in FI_PERMS:
                sp = T[np.arange(10), j, pi]
                aucs.append(roc_auc_score(Y, sp)); bas.append(ba_auc(Y, sp, 0.5)[0])
                tps.append(np.mean(np.where(Y == 1, sp, 1 - sp)))
            d_auc[j] = base_auc - np.mean(aucs); d_ba[j] = base_ba - np.mean(bas); d_tp[j] = base_tp - np.mean(tps)
        hp[name] = (d_auc, d_ba, d_tp)
    for j, f in enumerate(FEATS):
        cj = C[:, j]
        sgn = np.sign(cj.mean())
        fi_rows.append(dict(week=w, week_label=WKL[w], feature_set=fs, feature=f,
                            LR_coef_mean=cj.mean(), LR_coef_sd=cj.std(ddof=1),
                            LR_sign_stability=np.mean(np.sign(cj) == sgn), LR_coef_full_data=full[j],
                            LR_permimp_dAUC=hp['LR'][0][j], LR_permimp_dBA=hp['LR'][1][j],
                            LR_permimp_dTrueClassProb=hp['LR'][2][j],
                            RF_permimp_dAUC=hp['RF'][0][j], RF_permimp_dBA=hp['RF'][1][j],
                            RF_permimp_dTrueClassProb=hp['RF'][2][j],
                            RF_impurity_mean=IMP[:, j].mean(), RF_impurity_sd=IMP[:, j].std(ddof=1)))
fi = pd.DataFrame(fi_rows)
fi.to_csv(os.path.join(OUT, 'ml_feature_importance.csv'), index=False)
print(f'importance done {time.time() - T0:.0f}s')

# ------------------------------------------------------------------ Stage 6
prim = perf[prim_mask & (perf.week >= 1)].set_index('week')
sig = {w: bool(prim.loc[w, 'perm_p_BA'] < 0.05) for w in range(1, 7)}
earliest_rule = None
for w in range(1, 7):
    if all(sig[k] for k in range(w, 7)):
        earliest_rule = w
        break
any_sig = perf[(perf.week >= 1) & ((perf.perm_p_BA < 0.05) | (perf.perm_p_AUC < 0.05))]
earliest_any = int(any_sig.week.min()) if len(any_sig) else None
earliest_any_rows = any_sig[any_sig.week == earliest_any] if earliest_any else any_sig
prim_sig_weeks = [w for w in range(1, 7) if sig[w]]
earliest_prim_any = min(prim_sig_weeks) if prim_sig_weeks else None
rho_ba = stats.spearmanr(range(1, 7), prim.loc[range(1, 7), 'balanced_accuracy'])
rho_auc = stats.spearmanr(range(1, 7), prim.loc[range(1, 7), 'AUC'])
pmp = pm[(pm.level == 'mouse') & (pm.model == 'LR') & (pm.feature_set.isin(['A', 'Base']))]
mis = {WKL[w]: sorted(pmp[(pmp.week == w) & (~pmp.correct)].mouse.tolist()) for w in WEEKS}
mis_count = pmp[pmp.week >= 1].groupby('mouse').correct.apply(lambda c: int((~c).sum())).to_dict()
fi_week = earliest_rule or earliest_prim_any or 6

# ------------------------------------------------------------------ figures
def wk_axis(ax):
    ax.set_xticks(WEEKS); ax.set_xticklabels(WKL); ax.set_xlim(-0.3, 6.3)


def save(fig, name, svg=True):
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight', facecolor='white')
    if svg:
        fig.savefig(os.path.join(FIG, name + '.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def series(level, fs, model, col):
    d = perf[(perf.level == level) & (perf.model == model) &
             ((perf.feature_set == fs) | (perf.feature_set == 'Base'))].sort_values('week')
    return d


# 1. performance vs week
fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey='row')
for c, fs in enumerate(SETS):
    for r, (met, lo, hi, pc) in enumerate([('balanced_accuracy', 'BA_boot_lo', 'BA_boot_hi', 'perm_p_BA'),
                                           ('AUC', 'AUC_boot_lo', 'AUC_boot_hi', 'perm_p_AUC')]):
        ax = axes[r, c]
        ax.axhline(0.5, color=GREY, ls=':', lw=1.2)
        lines = [('mouse', m, '-') for m in MODELS]
        if fs == 'A':
            lines.append(('recording', 'LR', '--'))
        for lvl, m, ls in lines:
            d = series(lvl, fs, m, met)
            col = MCOL[m]
            off = {'LR': -0.08, 'SVM': 0.0, 'RF': 0.08}[m] + (0.04 if lvl == 'recording' else 0)
            x = d.week.values + off
            if lvl == 'mouse' and m == 'LR':
                ax.fill_between(d.week.values, d[lo], d[hi], color=col, alpha=0.12, lw=0)
            ax.plot(x, d[met], ls=ls, color=col, lw=2.4 if m == 'LR' and lvl == 'mouse' else 1.6,
                    marker='o', ms=4.5, mfc='white', zorder=3)
            sg = d[pc] < 0.05
            ax.scatter(x[sg.values], d[met][sg.values], s=90, marker='*', color=col, zorder=4, edgecolor='k',
                       linewidth=0.4)
        wk_axis(ax)
        ax.set_ylim(-0.02, 1.05)
        if c == 0:
            ax.set_ylabel('Balanced accuracy (LOMO)' if r == 0 else 'ROC-AUC (LOMO)')
        if r == 0:
            ax.set_title(f'Feature set {SETNAME[fs]}', fontsize=12)
        if r == 1:
            ax.set_xlabel('Session')
handles = [Line2D([], [], color=MCOL['LR'], lw=2.4, marker='o', mfc='white', label='LR-L2 (primary)'),
           Line2D([], [], color=MCOL['SVM'], lw=1.6, marker='o', mfc='white', label='Linear SVM'),
           Line2D([], [], color=MCOL['RF'], lw=1.6, marker='o', mfc='white', label='Random forest (exploratory)'),
           Line2D([], [], color=MCOL['LR'], lw=1.6, ls='--', marker='o', mfc='white',
                  label='LR, recording-level (set A only)'),
           Patch(color=MCOL['LR'], alpha=0.15, label='LR mouse-level 95% bootstrap CI'),
           Line2D([], [], color='k', marker='*', ls='', ms=11, label='exact permutation p < 0.05'),
           Line2D([], [], color=GREY, ls=':', label='chance (0.5)')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=10)
fig.suptitle('Leave-one-mouse-out classification of Exercise-trained vs Control (sedentary), by session', fontsize=14, y=1.0)
fig.tight_layout()
save(fig, 'S5_performance_vs_week')

# 2. confusion matrices (primary)
fig, axes = plt.subplots(1, 7, figsize=(17, 3.3))
for w in WEEKS:
    ax = axes[w]
    r = perf[(perf.level == 'mouse') & (perf.model == 'LR') & (perf.week == w) &
             (perf.feature_set.isin(['A', 'Base']))].iloc[0]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    frac = cm / cm.sum(1, keepdims=True)
    ax.imshow(frac, cmap='Greys', vmin=0, vmax=1.6)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha='center', va='center', fontsize=15, fontweight='bold',
                    color=(CTL, HYP)[i] if i == j else WINE)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Ctl', 'Hyp'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Ctl', 'Hyp'] if w == 0 else ['', ''])
    for sp in ax.spines.values():
        sp.set_visible(False)
    star = ' *' if r.perm_p_BA < 0.05 else ''
    ax.set_title(f'{WKL[w]}{star}\nBA {r.balanced_accuracy:.2f}, p={r.perm_p_BA:.3f}', fontsize=10.5)
    ax.set_xlabel('Predicted', fontsize=10)
    if w == 0:
        ax.set_ylabel('True', fontsize=10)
fig.suptitle('Primary model (LR-L2, feature set A, mouse-level LOMO): confusion matrices '
             '(Base = absolute values, negative control; * exact permutation p < 0.05)', fontsize=12, y=1.03)
save(fig, 'S5_confusion_matrices_primary')

# 3. per-mouse probability heatmap (primary) + recording-level
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
order = CONTROL + HYPER
for ax, lvl, ttl in [(axes[0], 'mouse', 'Mouse-level LR (primary)'), (axes[1], 'recording', 'Recording-level LR')]:
    d = pm[(pm.level == lvl) & (pm.model == 'LR') & (pm.feature_set.isin(['A', 'Base']))]
    M = d.pivot(index='mouse', columns='week', values='score').loc[order]
    im = ax.imshow(M.values, cmap='RdBu_r', norm=TwoSlopeNorm(vcenter=0.5, vmin=0, vmax=1), aspect='auto')
    for i, m in enumerate(order):
        for w in WEEKS:
            v = M.loc[m, w]
            wrong = (v >= 0.5) != bool(Y[m])
            ax.text(w, i, f'{v:.2f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(v - 0.5) > 0.32 else 'k', fontweight='bold' if wrong else 'normal')
            if wrong:
                ax.add_patch(plt.Rectangle((w - 0.5, i - 0.5), 1, 1, fill=False, ec='k', lw=1.8))
    ax.axhline(3.5, color='k', lw=2)
    ax.set_xticks(WEEKS); ax.set_xticklabels(WKL)
    ax.set_yticks(range(10)); ax.set_yticklabels([f'mouse {m}' for m in order])
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(CTL if m in CONTROL else HYP); t.set_fontweight('bold')
    ax.set_title(ttl, fontsize=12)
    ax.set_xlabel('Session')
    ax.spines[:].set_visible(False)
axes[0].text(-2.75, 1.5, 'Control', rotation=90, va='center', ha='center', color=CTL, fontweight='bold',
             transform=axes[0].transData)
axes[0].text(-2.75, 6.5, 'Exercise-trained', rotation=90, va='center', ha='center', color=HYP, fontweight='bold',
             transform=axes[0].transData)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label('Held-out P(exercise-trained); threshold 0.5')
fig.suptitle('Held-out predicted probability per mouse (feature set A; Base = absolute). '
             'Boxed bold = misclassified at 0.5', fontsize=12.5)
save(fig, 'S5_per_mouse_probability_heatmap')

# key weeks (fixed: Base, W2, W4, W6 + the Stage-6 week if different)
KEY = sorted(set([0, 2, 4, 6] + ([fi_week] if fi_week else [])))
# post hoc (labelled as such): if the Stage-6 rule is not met, also show the earliest significant
# mouse-level LR configuration of any feature set
POSTHOC = None
if earliest_rule is None and len(earliest_any_rows):
    cand = earliest_any_rows[(earliest_any_rows.level == 'mouse') & (earliest_any_rows.model == 'LR')]
    cand = cand if len(cand) else earliest_any_rows[earliest_any_rows.level == 'mouse']
    if len(cand):
        POSTHOC = (int(cand.iloc[0].week), cand.iloc[0].feature_set)
PANELS = [(w, 'Base' if w == 0 else 'A', '') for w in KEY]
if POSTHOC:
    PANELS.append((POSTHOC[0], POSTHOC[1], 'post hoc'))

# 4. ROC curves
fig, axes = plt.subplots(1, len(PANELS), figsize=(3.9 * len(PANELS), 4.2))
for ax, (w, fs, tag) in zip(axes, PANELS):
    ax.plot([0, 1], [0, 1], color=GREY, ls=':', lw=1)
    for m in MODELS:
        s = SCORES[('mouse', w, fs, m)]
        fpr, tpr, _ = roc_curve(Y, s)
        a = roc_auc_score(Y, s)
        ax.step(fpr, tpr, where='post', color=MCOL[m], lw=2.3 if m == 'LR' else 1.5, label=f'{m} AUC={a:.2f}')
    if ('rec', w, fs, 'LR') in SCORES:
        s = SCORES[('rec', w, fs, 'LR')]
        fpr, tpr, _ = roc_curve(Y, s)
        ax.step(fpr, tpr, where='post', color=MCOL['LR'], ls='--', lw=1.4,
                label=f'LR-rec AUC={roc_auc_score(Y, s):.2f}')
    ttl = WKL[w] + (' (negative control)' if w == 0 else f', set {fs}')
    ax.set_title(ttl + (f'\n({tag}: only significant week)' if tag else ''), fontsize=11.5,
                 color=GREY if tag else 'k')
    ax.set_xlabel('1 − specificity'); ax.set_aspect('equal')
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=8.5, loc='lower right', frameon=False)
axes[0].set_ylabel('Sensitivity')
fig.suptitle('Held-out ROC curves (10 LOMO predictions; Base = absolute; 4 controls × 6 exercise-trained '
             '→ AUC steps of 1/24)', fontsize=12, y=1.04)
fig.tight_layout()
save(fig, 'S5_roc_curves_key_weeks')

# 5. feature importance
fiw = [(w, 'A', '') for w in sorted(set([fi_week, 6]))]
if POSTHOC:
    fiw = [(POSTHOC[0], POSTHOC[1], 'post hoc')] + fiw
fig, axes = plt.subplots(len(fiw), 3, figsize=(16, 5.2 * len(fiw)), squeeze=False)
for r, (w, fsx, tag) in enumerate(fiw):
    d = fi[(fi.week == w) & (fi.feature_set == fsx)].copy()
    lbl = f'{WKL[w]} set {fsx}' + (f' ({tag})' if tag else '')
    d = d.reindex(d.LR_coef_mean.abs().sort_values().index)
    yy = np.arange(len(d))
    ax = axes[r, 0]
    cols = [HYP if v > 0 else CTL for v in d.LR_coef_mean]
    ax.barh(yy, d.LR_coef_mean, xerr=d.LR_coef_sd, color=cols, alpha=0.85, error_kw=dict(lw=1, ecolor=INK))
    ax.set_yticks(yy); ax.set_yticklabels([f'{FLAB[f]}  ({s:.0%})' for f, s in zip(d.feature, d.LR_sign_stability)],
                                          fontsize=9.5)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_xlabel('Standardised LR coefficient (mean ± SD, 10 folds)')
    ax.set_title(f'{lbl}: LR coefficients\n(+ → exercise-trained; % = sign stability)', fontsize=11.5)
    ax = axes[r, 1]
    ax.barh(yy, d.LR_permimp_dTrueClassProb, color=WINE, alpha=0.8, height=0.4, label='LR', align='edge')
    ax.barh(yy - 0.4, d.RF_permimp_dTrueClassProb, color=MCOL['RF'], alpha=0.8, height=0.4, label='RF',
            align='edge')
    ax.set_yticks(yy); ax.set_yticklabels([FLAB[f] for f in d.feature], fontsize=9.5)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_xlabel('Drop in mean held-out true-class probability')
    ax.set_title(f'{lbl}: held-out permutation importance\n({N_FI_PERM} permutations of each feature)',
                 fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    ax = axes[r, 2]
    ax.barh(yy, d.RF_impurity_mean, xerr=d.RF_impurity_sd, color=MCOL['RF'], alpha=0.8,
            error_kw=dict(lw=1, ecolor=INK))
    ax.set_yticks(yy); ax.set_yticklabels([FLAB[f] for f in d.feature], fontsize=9.5)
    ax.set_xlabel('Mean decrease in impurity (mean ± SD)')
    ax.set_title(f'{lbl}: RF impurity importance\n(biased; exploratory only)', fontsize=11.5)
fig.suptitle('Feature importance (A = change from own baseline; B = absolute)', fontsize=13.5, y=1.0)
fig.tight_layout()
save(fig, 'S5_feature_importance')

# 6. permutation null distributions (primary)
fig, axes = plt.subplots(2, len(PANELS), figsize=(3.9 * len(PANELS), 6.6), sharey='row')
for c, (w, fs, tag) in enumerate(PANELS):
    nl = NULL[(NULL.level == 'mouse') & (NULL.week == w) & (NULL.feature_set == fs) & (NULL.model == 'LR')]
    r = perf[(perf.level == 'mouse') & (perf.model == 'LR') & (perf.week == w) & (perf.feature_set == fs)].iloc[0]
    for rr, (col, obs, p, lab) in enumerate([('BA', r.balanced_accuracy, r.perm_p_BA, 'Balanced accuracy'),
                                             ('AUC', r.AUC, r.perm_p_AUC, 'ROC-AUC')]):
        ax = axes[rr, c]
        bins = np.arange(-1 / 48, 1 + 1 / 24, 1 / 24)
        ax.hist(nl[col], bins=bins, color=GREY, alpha=0.6, edgecolor='white')
        ax.axvline(obs, color=WINE, lw=2.4)
        ax.axvline(0.5, color=GREY, ls=':', lw=1)
        ax.text(0.03, 0.95, f'obs = {obs:.2f}\np = {p:.3f}', transform=ax.transAxes, va='top', fontsize=10,
                color=WINE, fontweight='bold')
        ax.set_xlabel(f'{lab} under relabelling')
        if rr == 0:
            ax.set_title(WKL[w] + (' (neg. control)' if w == 0 else f', set {fs}') +
                         (f'\n({tag})' if tag else ''), fontsize=12, color=GREY if tag else 'k')
        if c == 0:
            ax.set_ylabel('Count (of 210)')
fig.suptitle('Exact permutation nulls, LR-L2 mouse-level LOMO (all 210 4/6 relabellings; entire LOMO re-run)',
             fontsize=12.5, y=1.0)
fig.tight_layout()
save(fig, 'S5_permutation_null')

# 7. pipeline diagram
fig, ax = plt.subplots(figsize=(14, 6.4)); ax.axis('off'); ax.set_xlim(0, 14); ax.set_ylim(0, 6.4)


def box(x, y, w, h, title, body, ec=WINE, fc='#F3ECEE', tc=WINE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.28, title, ha='center', va='top', fontsize=11, fontweight='bold', color=tc)
    ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha='center', va='center', fontsize=9.3, color=INK)


def arrow(x0, y0, x1, y1, col=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=15, color=col, lw=1.5))


box(0.15, 3.6, 2.5, 2.3, 'Input (per week)', '10 mice × 13 ECG features\nmouse-week medians\nA: Δ from own baseline\n'
    'B: absolute · C: cumulative Δ')
box(3.15, 3.6, 2.3, 2.3, 'LOMO split', 'fold i = 1…10\n9 training mice\n(3–4 Ctl + 5–6 Ex)\n1 held-out mouse')
# training lane
ax.add_patch(FancyBboxPatch((5.95, 3.35), 4.9, 2.8, boxstyle='round,pad=0.02,rounding_size=0.12', fc='white',
                            ec=GREY, lw=1.2, ls='--'))
ax.text(8.4, 5.95, 'Pipeline fitted on the 9 training mice ONLY', ha='center', fontsize=10, color=GREY,
        style='italic')
box(6.15, 3.6, 2.15, 2.0, 'StandardScaler', 'mean / SD from\ntraining mice', fc='#E6F3F6', ec=HYP, tc=HYP)
box(8.5, 3.6, 2.15, 2.0, 'Classifier', 'LR-L2 C=1 (primary)\nlinear SVM C=1\nRF 500 trees, depth≤3\n'
    'class_weight=balanced', fc='#E6F3F6', ec=HYP, tc=HYP)
box(11.3, 3.6, 2.5, 2.3, 'Predict held-out', 'transform with the\ntraining scaler →\nP(exercise-trained)\nfor 1 mouse')
arrow(2.67, 4.75, 3.13, 4.75); arrow(5.47, 4.75, 6.13, 4.6); arrow(8.32, 4.6, 8.48, 4.6); arrow(10.67, 4.6, 11.28, 4.75)
box(11.3, 0.45, 2.5, 2.3, 'Metrics', '10 held-out scores →\nBA, sens, spec, AUC,\nconfusion matrix\n'
    'Wilson + bootstrap CI', fc='#FBF0E4', ec=CTL, tc=CTL)
arrow(12.55, 3.58, 12.55, 2.77)
box(6.15, 0.45, 4.5, 2.3, 'Exact permutation test', 'repeat the ENTIRE LOMO pipeline\nfor all C(10,4) = 210 '
    '4/6 label\nassignments → null of BA and AUC\np = fraction ≥ observed (min 1/210)', fc='#FBF0E4', ec=CTL, tc=CTL)
arrow(11.28, 1.6, 10.67, 1.6)
box(0.15, 0.45, 5.3, 2.3, 'Leakage prevention', '• whole mouse held out (all its recordings)\n'
    '• scaling fitted inside the fold\n• hyper-parameters fixed a priori (no tuning)\n'
    '• baseline used only within the same mouse\n• labels = verified allocation only', fc='white', ec=GREY,
    tc=INK)
ax.plot([11.75, 11.75, 4.3, 4.3], [3.58, 3.12, 3.12, 3.3], color=GREY, lw=1.3, ls='--')
arrow(4.3, 3.25, 4.3, 3.58)
ax.text(8.0, 2.88, 'next fold (×10): a different mouse is held out', fontsize=9.5, color=GREY, ha='center',
        style='italic')
ax.text(0.15, 6.25, 'Supervised ML pipeline: leave-one-mouse-out with in-fold scaling and exact permutation inference',
        fontsize=13, fontweight='bold', color=INK)
save(fig, 'S5_ml_pipeline_diagram')
print(f'figures done {time.time() - T0:.0f}s')

# ------------------------------------------------------------------ summary tables
def f3(x):
    return '–' if pd.isna(x) else f'{x:.3f}'


def f2(x):
    return '–' if pd.isna(x) else f'{x:.2f}'


req = perf.copy()
req['Week'] = req.week_label
req['Model'] = np.where(req.level == 'recording', req.model + ' (rec-level)', req.model)
req['Feature set'] = req.feature_set.map({'A': 'A', 'B': 'B', 'C': 'C', 'Base': 'Base-abs'})
req_tab = req[['Week', 'Model', 'Feature set', 'balanced_accuracy', 'sensitivity', 'specificity', 'AUC', 'perm_p_BA',
               'perm_p_AUC', 'interpretation']].rename(columns={
    'balanced_accuracy': 'Balanced Accuracy', 'sensitivity': 'Sensitivity', 'specificity': 'Specificity',
    'perm_p_BA': 'perm p (BA)', 'perm_p_AUC': 'perm p (AUC)', 'interpretation': 'Interpretation'})
req_tab.to_csv(os.path.join(OUT, 'ml_stage6_required_table.csv'), index=False)


def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(fmt.get(c, lambda v: str(v))(r[c]) if not isinstance(r[c], float) or c not in fmt
                                     else fmt[c](r[c]) for c in cols) + ' |')
    return '\n'.join(out)


numf = {c: f2 for c in ['Balanced Accuracy', 'Sensitivity', 'Specificity', 'AUC']}
numf.update({'perm p (BA)': f3, 'perm p (AUC)': f3})
with open(os.path.join(OUT, 'ml_stage6_required_table.md'), 'w') as fh:
    fh.write(md_table(req_tab, numf) + '\n')

# ------------------------------------------------------------------ key numbers json
def prow(lvl, w, fs, m):
    r = perf[(perf.level == lvl) & (perf.week == w) & (perf.feature_set == fs) & (perf.model == m)].iloc[0]
    return {k: (float(r[k]) if isinstance(r[k], (float, np.floating, int, np.integer)) else r[k]) for k in
            ['balanced_accuracy', 'sensitivity', 'specificity', 'accuracy', 'acc_wilson_lo', 'acc_wilson_hi', 'AUC',
             'BA_boot_lo', 'BA_boot_hi', 'AUC_boot_lo', 'AUC_boot_hi', 'perm_p_BA', 'perm_p_AUC', 'interpretation']}


key = {
    'n_mice': 10, 'n_control': 4, 'n_hypertrophy': 6, 'n_label_permutations': 210, 'min_perm_p': 1 / 210,
    'auc_granularity': 1 / 24, 'features': FEATS,
    'primary_model': 'LR-L2 C=1 balanced, feature set A, mouse-level LOMO',
    'baseline_negative_control_LR': prow('mouse', 0, 'Base', 'LR'),
    'baseline_negative_control_SVM': prow('mouse', 0, 'Base', 'SVM'),
    'baseline_negative_control_RF': prow('mouse', 0, 'Base', 'RF'),
    'primary_by_week': {WKL[w]: prow('mouse', w, 'A' if w else 'Base', 'LR') for w in WEEKS},
    'recording_level_LR_by_week': {WKL[w]: prow('recording', w, 'A' if w else 'Base', 'LR') for w in WEEKS},
    'primary_significant_weeks_BA': [WKL[w] for w in prim_sig_weeks],
    'earliest_week_prespecified_rule': WKL[earliest_rule] if earliest_rule else None,
    'earliest_week_primary_any_significant_BA': WKL[earliest_prim_any] if earliest_prim_any else None,
    'earliest_week_any_model_any_set_any_metric': WKL[earliest_any] if earliest_any else None,
    'earliest_any_configs': [f"{r.level}/{r.model}/set {r.feature_set}: BA={r.balanced_accuracy:.3f} "
                             f"p={r.perm_p_BA:.3f}, AUC={r.AUC:.3f} p={r.perm_p_AUC:.3f}"
                             for _, r in earliest_any_rows.iterrows()],
    'primary_trend_spearman_BA': {'rho': float(rho_ba.statistic), 'p': float(rho_ba.pvalue)},
    'primary_trend_spearman_AUC': {'rho': float(rho_auc.statistic), 'p': float(rho_auc.pvalue)},
    'primary_misclassified_mice_by_week': mis,
    'primary_weeks_misclassified_per_mouse_W1_6': {int(k): v for k, v in mis_count.items()},
    'n_significant_configs_BA_weeks1_6': int(((perf.week >= 1) & (perf.perm_p_BA < 0.05)).sum()),
    'n_configs_weeks1_6': int((perf.week >= 1).sum()),
    'feature_importance_week': WKL[fi_week],
    'posthoc_panel_config': (f'{WKL[POSTHOC[0]]} set {POSTHOC[1]} (LR, mouse-level; shown post hoc because the '
                             'pre-specified rule was not met)') if POSTHOC else None,
}
with open(os.path.join(OUT, 'ml_key_numbers.json'), 'w') as fh:
    json.dump(key, fh, indent=2, default=float)

# save small objects for the summary writer
perf.to_pickle(os.path.join(OUT, '_perf.pkl'))
print(json.dumps({k: key[k] for k in ['primary_significant_weeks_BA', 'earliest_week_prespecified_rule',
                                      'earliest_week_any_model_any_set_any_metric', 'earliest_any_configs',
                                      'primary_misclassified_mice_by_week']}, indent=1))
print(f'done {time.time() - T0:.0f}s')
