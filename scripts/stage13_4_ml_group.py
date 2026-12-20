# PLAIN-ENGLISH SUMMARY: Group-prediction tables and confusion matrices from the saved held-out predictions.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13 / Phase 8A: consolidated group-membership prediction results (v1 leakage-safe LOMO, verified labels).

Reads v1 05_Machine_Learning/ml_performance_by_week.csv and ml_per_mouse_predictions.csv (no refitting; the v1
numbers were independently reproduced in stage13_1_reproducibility.py). Confusion matrices are recomputed from the
per-mouse held-out predictions and checked against the v1 counts.
Outputs: 05_Machine_Learning/v2/S13_group_prediction_summary.csv/.md, S13_group_prediction_per_mouse.csv,
         figure S13_confusion_matrices
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import ML1, ML2, WKL, C_CTRL, C_EX, GREY, WINE, savefig, md_table, fmt_p  # noqa: E402

perf = pd.read_csv(ML1 / 'ml_performance_by_week.csv')
pm = pd.read_csv(ML1 / 'ml_per_mouse_predictions.csv')
CFG = {'Primary: LR, set A (Δ from baseline)': 'A', 'Post hoc: LR, set B (absolute)': 'B'}

rows, pmr, CMS = [], [], {}
for cname, fs in CFG.items():
    for w in range(7):
        f = 'Base' if w == 0 else fs
        r = perf[(perf.level == 'mouse') & (perf.model == 'LR') & (perf.week == w) & (perf.feature_set == f)].iloc[0]
        p = pm[(pm.level == 'mouse') & (pm.model == 'LR') & (pm.week == w) & (pm.feature_set == f)].sort_values('mouse')
        y, yh = p.true_label.values, p.predicted_label.values
        tp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 1)).sum())
        tn, fp = int(((yh == 0) & (y == 0)).sum()), int(((yh == 1) & (y == 0)).sum())
        assert (tp, fn, tn, fp) == (r.TP, r.FN, r.TN, r.FP), (cname, w)
        CMS[(cname, w)] = np.array([[tn, fp], [fn, tp]])
        wrong = p[~p.correct].mouse.tolist()
        rows.append(dict(config=cname, week=WKL[w], feature_set=f, accuracy=r.accuracy, acc_wilson_lo=r.acc_wilson_lo,
                         acc_wilson_hi=r.acc_wilson_hi, balanced_accuracy=r.balanced_accuracy, BA_boot_lo=r.BA_boot_lo,
                         BA_boot_hi=r.BA_boot_hi, sensitivity=r.sensitivity, specificity=r.specificity, AUC=r.AUC,
                         AUC_boot_lo=r.AUC_boot_lo, AUC_boot_hi=r.AUC_boot_hi, TP=tp, FN=fn, TN=tn, FP=fp,
                         perm_p_BA=r.perm_p_BA, perm_p_AUC=r.perm_p_AUC, null_BA_mean=r.null_BA_mean,
                         misclassified_mice=' '.join(map(str, wrong))))
        for _, q in p.iterrows():
            pmr.append(dict(config=cname, week=WKL[w], mouse=int(q.mouse), true_group=q.true_group,
                            P_exercise=q.score, predicted=q.predicted_group, correct=bool(q.correct)))
df = pd.DataFrame(rows)
df.to_csv(ML2 / 'S13_group_prediction_summary.csv', index=False)
pmd = pd.DataFrame(pmr)
pmd.to_csv(ML2 / 'S13_group_prediction_per_mouse.csv', index=False)
md = pd.DataFrame({'Config': df.config.str.split(':').str[0], 'Week': df.week,
                   'BA [boot 95% CI]': [f'{a:.2f} [{b:.2f}, {c:.2f}]' for a, b, c in zip(df.balanced_accuracy, df.BA_boot_lo, df.BA_boot_hi)],
                   'Sens': df.sensitivity.map('{:.2f}'.format), 'Spec': df.specificity.map('{:.2f}'.format),
                   'AUC [boot 95% CI]': [f'{a:.2f} [{b:.2f}, {c:.2f}]' for a, b, c in zip(df.AUC, df.AUC_boot_lo, df.AUC_boot_hi)],
                   'Acc [Wilson]': [f'{a:.2f} [{b:.2f}, {c:.2f}]' for a, b, c in zip(df.accuracy, df.acc_wilson_lo, df.acc_wilson_hi)],
                   'TP/FN/TN/FP': [f'{a}/{b}/{c}/{d}' for a, b, c, d in zip(df.TP, df.FN, df.TN, df.FP)],
                   'perm p BA': df.perm_p_BA.map(fmt_p), 'perm p AUC': df.perm_p_AUC.map(fmt_p),
                   'Misclassified': df.misclassified_mice})
(ML2 / 'S13_group_prediction_summary.md').write_text(md_table(md))
wide = pmd.pivot_table(index=['config', 'mouse', 'true_group'], columns='week', values='P_exercise').reindex(columns=WKL)
wide.round(2).to_csv(ML2 / 'S13_group_prediction_per_mouse_wide.csv')
print(md.to_string())

# ------------------------------------------------------------------ confusion matrices
fig, axes = plt.subplots(2, 7, figsize=(19, 6.6))
for i, cname in enumerate(CFG):
    for w in range(7):
        ax = axes[i, w]
        cm = CMS[(cname, w)]
        r = df[(df.config == cname) & (df.week == WKL[w])].iloc[0]
        ax.imshow(np.array([[1, 0], [0, 1]]), cmap=plt.matplotlib.colors.ListedColormap(['#F4F4F5', '#E6EEF0']), vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ok = a == b
                ax.text(b, a, str(cm[a, b]), ha='center', va='center', fontsize=17, fontweight='bold',
                        color=(C_CTRL if a == 0 else C_EX) if ok else WINE)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Ctrl', 'Ex'], fontsize=9.5); ax.set_yticklabels(['Ctrl', 'Ex'], fontsize=9.5)
        if w == 0:
            ax.set_ylabel(('Primary LR, set A\n' if i == 0 else 'Post hoc LR, set B\n') + 'True group', fontsize=10)
        if i == 1:
            ax.set_xlabel('Predicted', fontsize=10)
        star = '*' if r.perm_p_BA < 0.05 else ''
        ax.set_title(f'{WKL[w]}{" (abs)" if w == 0 else ""}\nBA {r.balanced_accuracy:.2f}{star} (p={r.perm_p_BA:.3f})\n'
                     f'AUC {r.AUC:.2f} (p={r.perm_p_AUC:.3f})', fontsize=9.5)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GREY)
fig.suptitle('Held-out (leave-one-mouse-out) confusion matrices, n = 4 Control vs 6 Exercise-trained; '
             'exact 210-relabelling p; * p(BA) < 0.05. Base uses absolute values (negative control) in both rows.',
             fontsize=11.5)
fig.tight_layout()
savefig(fig, 'S13_confusion_matrices')
print('done')
