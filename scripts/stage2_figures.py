# PLAIN-ENGLISH SUMMARY: FIGURES for the study design, the analysis workflow and quality control.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 2 figures: study design timeline, analysis workflow, QC overview."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
FIG = os.path.join(ROOT, '07_Graphs_and_Figures')
os.makedirs(FIG, exist_ok=True)
CTL, HYP, GREY, WINE, INK = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B', '#2B2D42'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 200, 'figure.facecolor': 'white'})

allr = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'recordings_all.csv'))
clean = allr[~allr.exclude]
# day offsets: median recording date per week relative to baseline median (session nights span midnight)
dt = pd.to_datetime(clean.date + ' ' + clean.time)
dt = dt - pd.to_timedelta((dt.dt.hour < 12).astype(int), unit='D')  # night of the session
day = (dt - dt[clean.week == 0].min().normalize()).dt.days
days = clean.assign(day=day).groupby('week').day.median().round().astype(int).tolist()
WK = ['Baseline', 'Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5', 'Week 6']

# ------------------------------------------------------------------ study design
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.set_xlim(-3, 44); ax.set_ylim(-2.2, 3.2); ax.axis('off')
ax.plot([0, days[-1]], [1, 1], color=GREY, lw=2, zorder=1)
for w, d in enumerate(days):
    ax.scatter(d, 1, s=160, color=INK if w == 0 else WINE, zorder=3, edgecolor='white', linewidth=2)
    ax.text(d, 1.55, WK[w], ha='center', fontsize=11, fontweight='bold', color=INK)
    ax.text(d, 0.35, f'day {d}', ha='center', fontsize=10, color=GREY)
    n = len(clean[clean.week == w])
    ax.text(d, -0.05, f'{n} rec.', ha='center', fontsize=10, color=GREY)
ax.text(-3, 2.75, 'Longitudinal ECG protocol: 7 overnight recording sessions per mouse', fontsize=13, fontweight='bold', color=INK)
ax.add_patch(FancyBboxPatch((-2.5, -2.0), 20, 1.25, boxstyle='round,pad=0.02,rounding_size=0.25', fc='#FBF0E4', ec=CTL, lw=1.5))
ax.text(-1.8, -1.2, 'Control (sedentary), n = 4', fontsize=11.5, fontweight='bold', color=CTL)
ax.text(-1.8, -1.72, 'C_P_A_1–4  ·  coded mice 7, 4, 8, 3', fontsize=10, color=INK)
ax.add_patch(FancyBboxPatch((19.5, -2.0), 23.5, 1.25, boxstyle='round,pad=0.02,rounding_size=0.25', fc='#E6F3F6', ec=HYP, lw=1.5))
ax.text(20.2, -1.2, 'Exercise-trained, n = 6', fontsize=11.5, fontweight='bold', color=HYP)
ax.text(20.2, -1.72, 'P_A_1–6  ·  coded mice 2, 9, 1, 5, 0, 6  ·  exercise protocol', fontsize=10, color=INK)
fig.savefig(os.path.join(FIG, 'S2_study_design.png'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'S2_study_design.svg'), bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------------ workflow
fig, ax = plt.subplots(figsize=(13.6, 4.6)); ax.axis('off'); ax.set_xlim(0, 13.6); ax.set_ylim(0, 4.6)
boxes = [
    (0.2, 2.6, 'Raw data', 'Coded workbook\n(Baseline–W5)\n+ Week-6 reorganised\nresults (10 folders)', '#F3ECEE'),
    (2.75, 2.6, 'Label audit', 'Exact W6 match\n→ 10 verified labels\n4 Control · 6 Exercise', '#F3ECEE'),
    (5.3, 2.6, 'Quality control', '1,608 → 1,587 rec.\nHR-corrected intervals\nweek-norm. amplitude', '#F3ECEE'),
    (7.85, 2.6, 'Aggregation', '70 mouse-weeks\nmedian + IQR\nΔ from own baseline', '#F3ECEE'),
]
for x, y, h, b, c in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 2.25, 1.7, boxstyle='round,pad=0.02,rounding_size=0.12', fc=c, ec=WINE, lw=1.3))
    ax.text(x + 1.125, y + 1.42, h, ha='center', fontsize=11.5, fontweight='bold', color=WINE)
    ax.text(x + 1.125, y + 0.68, b, ha='center', va='center', fontsize=9.6, color=INK)
for i in range(3):
    ax.add_patch(FancyArrowPatch((boxes[i][0] + 2.27, 3.45), (boxes[i + 1][0] - 0.02, 3.45), arrowstyle='-|>', mutation_scale=16, color=GREY, lw=1.5))
outs = [(10.55, 3.35, 'Statistics', 'LMM · exact permutation · g'), (10.55, 2.05, 'Machine learning', 'LOMO · LR / SVM / RF'),
        (10.55, 0.75, 'Time-response model', 'X(t)=X₀+α f(t)+ε')]
for x, y, h, b in outs:
    ax.add_patch(FancyBboxPatch((x, y), 2.95, 1.0, boxstyle='round,pad=0.02,rounding_size=0.12', fc='white', ec=HYP, lw=1.3))
    ax.text(x + 1.475, y + 0.66, h, ha='center', fontsize=10.5, fontweight='bold', color=HYP)
    ax.text(x + 1.475, y + 0.27, b, ha='center', fontsize=9.4, color=INK)
    ax.add_patch(FancyArrowPatch((10.1, 3.45), (x - 0.02, y + 0.5), arrowstyle='-|>', mutation_scale=14, color=GREY, lw=1.3,
                                 connectionstyle='arc3,rad=0'))
ax.text(0.2, 1.6, 'Unit of analysis = mouse (n = 10).  Recordings are never treated as independent animals.', fontsize=10.5, color=INK, style='italic')
ax.text(0.2, 1.1, 'QC rules were fixed before the group labels were used.', fontsize=10.5, color=INK, style='italic')
fig.savefig(os.path.join(FIG, 'S2_analysis_workflow.png'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'S2_analysis_workflow.svg'), bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------------ QC overview
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1.1, 1]})
ok = allr[~allr.exclude]; ex = allr[allr.exclude]
a1.scatter(ok.HR, ok.QRS, s=8, color=GREY, alpha=0.35, label=f'kept (n = {len(ok)})')
a1.scatter(ex.HR, ex.QRS, s=28, color=WINE, marker='x', label=f'excluded (n = {len(ex)})')
a1.axvline(300, color=WINE, ls='--', lw=1)
dupr = ex[ex.exclusion_reason.str.contains('duplicate')]
for _, r in dupr.iterrows():
    a1.annotate('exact duplicate', (r.HR, r.QRS), xytext=(r.HR - 120, r.QRS + 9), fontsize=9, color=WINE, arrowprops=dict(arrowstyle='-', color=WINE, lw=0.8)); a1.axhline(20, color=WINE, ls='--', lw=1)
a1.text(305, a1.get_ylim()[1] * 0.93, 'HR = 300 bpm', color=WINE, fontsize=9.5)
a1.text(a1.get_xlim()[1] * 0.98, 21, 'QRS = 20 ms', color=WINE, fontsize=9.5, ha='right')
a1.set_xlabel('Heart rate (bpm)'); a1.set_ylabel('QRS duration (ms)'); a1.set_title('Quality control: every recording')
a1.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 0.86))
mice = [3, 4, 7, 8, 0, 1, 2, 5, 6, 9]
M = np.array([[len(ok[(ok.mouse == m) & (ok.week == w)]) for w in range(7)] for m in mice])
im = a2.imshow(M, cmap='Greys', vmin=0, vmax=40, aspect='auto')
for i in range(10):
    for j in range(7):
        a2.text(j, i, M[i, j], ha='center', va='center', fontsize=9.5, color='white' if M[i, j] > 22 else INK)
a2.set_xticks(range(7), ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']); a2.set_yticks(range(10), [f'M{m}' for m in mice])
for t, m in zip(a2.get_yticklabels(), mice):
    t.set_color(CTL if m in (3, 4, 7, 8) else HYP); t.set_fontweight('bold')
a2.set_title('Recordings kept per mouse-week')
a2.axhline(3.5, color='white', lw=3)
a2.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'S2_quality_control.png'), bbox_inches='tight')
plt.close(fig)
print('days', days)
