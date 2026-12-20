# PLAIN-ENGLISH SUMMARY: Re-computes the headline numbers with independent code and checks they match.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13 / Phase 7.1: independent re-computation of the v1 headline numbers.

Nothing from the v1 scripts is imported: the statistics are recomputed from 03_Cleaned_Data/mouse_week_long.csv
with fresh code, and the primary/post-hoc ML results are recomputed with a fresh LOMO + 210-relabelling loop.
Output: 04_Statistical_Analysis/v2/S13_reproducibility.csv (+ .md)
"""
import sys
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import (STAT2, ML1, STAT1, MICE, ISC, LAB, OBS, load_mw, mw_vec, exact_perm_p,  # noqa: E402
                            hedges_g, holm, md_table)

mw = load_mw()
rows = []


def add(item, claimed, recomputed, v1_csv, tol):
    match = all(abs(a - b) <= tol for a, b in zip(np.atleast_1d(claimed), np.atleast_1d(recomputed)))
    rows.append(dict(item=item, MASTER_FINDINGS_value=claimed, recomputed_v2=recomputed, v1_csv_value=v1_csv,
                     tolerance=tol, match='MATCH' if match else 'MISMATCH'))


pw = pd.read_csv(STAT1 / 'S3_between_group_per_week.csv')


def v1(feature, week, col):
    return float(pw[(pw.feature == feature) & (pw.week == week)][col].iloc[0])


# ---------------- statistics: per-week exact permutation on Δ (mouse-week median − baseline median)
for feat, label in [('HR', 'HR Δ'), ('log_HRV', 'log HRV Δ'), ('log_rMSSD', 'log rMSSD Δ')]:
    D = np.column_stack([mw_vec(mw, w, f'{feat}_delta') for w in range(1, 7)])
    p = np.array([exact_perm_p(D[:, j]) for j in range(6)])
    g = np.array([hedges_g(D[ISC, j], D[~ISC, j]) for j in range(6)])
    ph = holm(p)
    if feat == 'HR':
        add('W5 HR Δ Hedges g', -1.75, round(g[4], 2), round(v1('HR', 5, 'hedges_g'), 2), 0.005)
        add('W5 HR Δ exact perm p', 0.014, round(p[4], 3), round(v1('HR', 5, 'perm_p'), 3), 0.0005)
        add('W6 HR Δ Hedges g', -1.47, round(g[5], 2), round(v1('HR', 6, 'hedges_g'), 2), 0.005)
        add('W6 HR Δ exact perm p', 0.038, round(p[5], 3), round(v1('HR', 6, 'perm_p'), 3), 0.0005)
        add('W5 HR Δ group difference (bpm)', -159.42, round(D[~ISC, 4].mean() - D[ISC, 4].mean(), 2),
            round(v1('HR', 5, 'diff_H_minus_C'), 2), 0.005)
        late = D[:, 3:].mean(1)
        add('Late (W4–W6) HR Δ g', -1.65, round(hedges_g(late[ISC], late[~ISC]), 2), np.nan, 0.005)
        add('Late (W4–W6) HR Δ exact perm p', 0.024, round(exact_perm_p(late), 3), np.nan, 0.0005)
    if feat == 'log_HRV':
        add('W5 log HRV Δ Hedges g', 2.61, round(g[4], 2), round(v1('log_HRV', 5, 'hedges_g'), 2), 0.005)
        add('W5 log HRV Δ exact perm p', 0.005, round(p[4], 3), round(v1('log_HRV', 5, 'perm_p'), 3), 0.0005)
        add('W5 log HRV Δ Holm p (6 weeks)', 0.029, round(ph[4], 3), round(v1('log_HRV', 5, 'perm_p_holm'), 3), 0.0005)
    if feat == 'log_rMSSD':
        add('W5 log rMSSD Δ Hedges g', 1.88, round(g[4], 2), round(v1('log_rMSSD', 5, 'hedges_g'), 2), 0.005)
        add('W5 log rMSSD Δ exact perm p', 0.019, round(p[4], 3), round(v1('log_rMSSD', 5, 'perm_p'), 3), 0.0005)

# ---------------- ML: primary LR set A (Base = absolute), post-hoc LR set B; fresh LOMO + 210 relabellings
FEATS = ['HR', 'log_HRV', 'CV', 'log_rMSSD', 'pNN50', 'PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'QTc', 'ST_RRcorr',
         'QT_dispersion', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
Y = (~ISC).astype(int)


def X_of(week, suffix):
    return np.column_stack([mw_vec(mw, week, f + suffix) for f in FEATS])


def lomo(X, y):
    s = np.zeros(10)
    for i in MICE:
        tr = np.array([j for j in MICE if j != i])
        p = Pipeline([('sc', StandardScaler()),
                      ('lr', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000))]).fit(X[tr], y[tr])
        s[i] = p.predict_proba(X[i:i + 1])[0, 1]
    return s


def ba_auc(y, s):
    pr = (s >= 0.5).astype(int)
    return 0.5 * (np.mean(pr[y == 1] == 1) + np.mean(pr[y == 0] == 0)), roc_auc_score(y, s)


def perm_eval(X):
    labs = (~LAB).astype(int)
    res = Parallel(n_jobs=16)(delayed(lambda yy: ba_auc(yy, lomo(X, yy)))(labs[k]) for k in range(210))
    res = np.array(res)
    ba0, auc0 = res[OBS]
    return ba0, auc0, float(np.mean(res[:, 0] >= ba0 - 1e-9)), float(np.mean(res[:, 1] >= auc0 - 1e-9))


perf = pd.read_csv(ML1 / 'ml_performance_by_week.csv')


def v1ml(week, fs, col):
    return float(perf[(perf.level == 'mouse') & (perf.week == week) & (perf.model == 'LR') &
                      (perf.feature_set == fs)][col].iloc[0])


claims_primary = {0: (0.71, 0.54, 0.148), 1: (0.71, 0.79, 0.152), 2: (0.54, 0.46, 0.352), 3: (0.38, 0.29, 0.724),
                  4: (0.38, 0.29, 0.724), 5: (0.79, 0.83, 0.081), 6: (0.58, 0.38, 0.333)}
ml_out = {}
for w in range(7):
    X = X_of(w, '_median') if w == 0 else X_of(w, '_delta')
    fs = 'Base' if w == 0 else 'A'
    ba, auc, pba, pauc = perm_eval(X)
    ml_out[f'primary_W{w}'] = dict(BA=ba, AUC=auc, p_BA=pba, p_AUC=pauc)
    cb, ca, cp = claims_primary[w]
    lab = 'Base' if w == 0 else f'W{w}'
    add(f'ML primary LR set {fs} {lab}: BA', cb, round(ba, 2), round(v1ml(w, fs, 'balanced_accuracy'), 2), 0.005)
    add(f'ML primary LR set {fs} {lab}: AUC', ca, round(auc, 2), round(v1ml(w, fs, 'AUC'), 2), 0.005)
    add(f'ML primary LR set {fs} {lab}: perm p (BA)', cp, round(pba, 3), round(v1ml(w, fs, 'perm_p_BA'), 3), 0.0005)
    print(lab, ba, auc, pba, pauc, flush=True)

ba, auc, pba, pauc = perm_eval(X_of(5, '_median'))
ml_out['posthoc_W5_setB'] = dict(BA=ba, AUC=auc, p_BA=pba, p_AUC=pauc)
add('ML post-hoc LR set B W5: BA', 0.92, round(ba, 2), round(v1ml(5, 'B', 'balanced_accuracy'), 2), 0.005)
add('ML post-hoc LR set B W5: AUC', 1.00, round(auc, 2), round(v1ml(5, 'B', 'AUC'), 2), 0.005)
add('ML post-hoc LR set B W5: perm p (BA)', 0.029, round(pba, 3), round(v1ml(5, 'B', 'perm_p_BA'), 3), 0.0005)
add('ML post-hoc LR set B W5: perm p (AUC)', 0.010, round(pauc, 3), round(v1ml(5, 'B', 'perm_p_AUC'), 3), 0.0005)

df = pd.DataFrame(rows)
df.to_csv(STAT2 / 'S13_reproducibility.csv', index=False)
(STAT2 / 'S13_reproducibility.md').write_text(md_table(df))
json.dump(ml_out, open(STAT2 / 'S13_reproducibility_ml.json', 'w'), indent=1)
print(df.to_string())
print('mismatches:', (df.match != 'MATCH').sum())
