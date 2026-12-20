# PLAIN-ENGLISH SUMMARY: CONFOUNDS. Recording order / time of night, why control HR rose, and the influence of mice 6 and 7 (sensitivity, not removal).
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 18: confound and sensitivity analyses that the earlier report flagged but did not test.

Plain-English purpose
---------------------
The exercised mice were always recorded first in each overnight session and the controls last. So the
group difference in heart rate (HR) and heart-rate variability (HRV) could, in principle, be a time-of-night
or recording-order effect rather than a training effect. The controls' HR also rose by ~145 bpm, which
needs checking for recording artefacts. Finally, two mice (exercised mouse 6 and control mouse 7) behave
like the other group; this script shows how the Week-5 result depends on them. Nothing here removes any
mouse from the primary analysis: every alternative is a sensitivity analysis.

Inputs (read only)
  03_Cleaned_Data/recordings_clean.csv   one row per QC-passed ECG segment (has date and clock time)
  03_Cleaned_Data/recordings_all.csv     every segment with its QC decision
  03_Cleaned_Data/mouse_week_long.csv    one row per mouse per session (median summaries, change from baseline)

Outputs
  13_Confound_Analysis/*.csv, key_numbers.json, RESULTS_SUMMARY.md
  07_Graphs_and_Figures/S18_*.png/.svg

Statistics used (all with the mouse as the unit):
  * exact permutation test of the difference in group means (all C(n, n_control) relabellings, two-sided);
  * Hedges g; Holm correction across the six post-baseline weeks within a feature (same family as the
    primary analysis);
  * a fixed-effects regression (mouse + group-by-week effects + clock hour) to estimate how HR changes with
    the clock time at which a mouse was recorded, using only variation WITHIN mice and WITHIN group-weeks;
    its uncertainty comes from a cluster bootstrap that resamples whole mice.
Run:  python scripts/stage18_confounds.py
"""
import itertools
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# ------------------------------------------------------------------ paths (relative to the project root)
ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))
DATA = ROOT / '03_Cleaned_Data'
OUT = ROOT / '13_Confound_Analysis'
FIG = ROOT / '07_Graphs_and_Figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 20261202                      # fixed seed for every bootstrap in this script
rng = np.random.default_rng(SEED)
B_BOOT = 2000
CONTROLS = [3, 4, 7, 8]
EXER = [0, 1, 2, 5, 6, 9]
MICE = list(range(10))
WEEKS = list(range(1, 7))
WKL = ['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']
C_CTRL, C_EX, GREY, WINE = '#CC7A22', '#168BA8', '#6B7280', '#7A1F2B'
GNAME = {'Control': 'Control (sedentary)', 'Hypertrophy': 'Exercise-trained'}
GCOL = {'Control': C_CTRL, 'Hypertrophy': C_EX}
FEATS = [('HR', 'HR', 'bpm'), ('log_HRV', 'log HRV', 'ln bpm'), ('log_rMSSD', 'log rMSSD', 'ln ms')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
KEY = {}
warnings.filterwarnings('ignore')   # statsmodels warns that the fixed-effects design is rank-deficient; the clock-hour slope is still identified


def savefig(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ small-sample statistics helpers
def exact_perm(y, is_ctrl):
    """Two-sided exact permutation p for mean(exercised) - mean(control), enumerating every relabelling
    that keeps the group sizes. Returns (observed difference, p, number of relabellings)."""
    y = np.asarray(y, float)
    n, nc = len(y), int(np.sum(is_ctrl))
    obs = y[~is_ctrl].mean() - y[is_ctrl].mean()
    tot = y.sum()
    count = 0
    combos = list(itertools.combinations(range(n), nc))
    for c in combos:
        sc = y[list(c)].sum()
        d = (tot - sc) / (n - nc) - sc / nc
        if abs(d) >= abs(obs) - 1e-9 * max(1.0, abs(obs)):
            count += 1
    return obs, count / len(combos), len(combos)


def exact_perm_median(y, is_ctrl):
    """Same as exact_perm but the statistic is the difference in group MEDIANS (robust to one odd mouse)."""
    y = np.asarray(y, float)
    n, nc = len(y), int(np.sum(is_ctrl))
    obs = np.median(y[~is_ctrl]) - np.median(y[is_ctrl])
    combos = list(itertools.combinations(range(n), nc))
    cnt = 0
    for c in combos:
        m = np.zeros(n, bool)
        m[list(c)] = True
        d = np.median(y[~m]) - np.median(y[m])
        cnt += abs(d) >= abs(obs) - 1e-9 * max(1.0, abs(obs))
    return obs, cnt / len(combos)


def hedges_g(c, h):
    c, h = np.asarray(c, float), np.asarray(h, float)
    n1, n2 = len(c), len(h)
    sp = np.sqrt(((n1 - 1) * c.var(ddof=1) + (n2 - 1) * h.var(ddof=1)) / (n1 + n2 - 2))
    return (1 - 3 / (4 * (n1 + n2) - 9)) * (h.mean() - c.mean()) / sp


def holm(p):
    return multipletests(np.asarray(p, float), method='holm')[1]


def aicc(sse, n, k):
    return n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


# ------------------------------------------------------------------ data
rec = pd.read_csv(DATA / 'recordings_clean.csv', low_memory=False)
rall = pd.read_csv(DATA / 'recordings_all.csv', low_memory=False)
mw = pd.read_csv(DATA / 'mouse_week_long.csv')
grp = mw.drop_duplicates('mouse').set_index('mouse').group

# Clock time of each segment, expressed as "hours after midnight of the session evening" so that a
# recording at 02:30 the next morning becomes 26.5 h (sessions run overnight, from ~22:30 to ~07:30).
dt = pd.to_datetime(rec.date + ' ' + rec.time)
night = (dt - pd.to_timedelta((dt.dt.hour < 12).astype(int), unit='D')).dt.normalize()
rec['clock_h'] = (dt - night).dt.total_seconds() / 3600


def hhmm(h):
    h = h % 24
    return f'{int(h):02d}:{int(round((h - int(h)) * 60)) % 60:02d}'


# =================================================================== A. recording schedule
sch = rec.groupby(['week', 'mouse', 'group']).agg(
    start_h=('clock_h', 'min'), median_h=('clock_h', 'median'), end_h=('clock_h', 'max'),
    n_segments=('clock_h', 'size'), HR_median=('HR', 'median')).reset_index()
sch['order_in_session'] = sch.groupby('week').start_h.rank(method='first').astype(int)
base_h = sch[sch.week == 0].set_index('mouse').median_h
sch['shift_from_baseline_h'] = sch.median_h - sch.mouse.map(base_h)
sch['start_clock'] = sch.start_h.map(hhmm)
sch['end_clock'] = sch.end_h.map(hhmm)
sch['group_label'] = sch.group.map(GNAME)
sch.sort_values(['week', 'order_in_session']).to_csv(OUT / 'S18_recording_schedule.csv', index=False)

# does every exercised mouse precede every control in each session?
order_rows = []
for w in range(7):
    s = sch[sch.week == w].sort_values('order_in_session')
    seq = ''.join('E' if g == 'Hypertrophy' else 'C' for g in s.group)
    order_rows.append(dict(week=WKL[w], order=' '.join(f'{m}{"E" if g == "Hypertrophy" else "C"}' for m, g in zip(s.mouse, s.group)),
                           all_exercised_first=(seq == 'EEEEEECCCC'),
                           exercised_window=f"{hhmm(s[s.group == 'Hypertrophy'].start_h.min())}–{hhmm(s[s.group == 'Hypertrophy'].end_h.max())}",
                           control_window=f"{hhmm(s[s.group == 'Control'].start_h.min())}–{hhmm(s[s.group == 'Control'].end_h.max())}",
                           gap_h=round(s[s.group == 'Control'].start_h.min() - s[(s.group == 'Hypertrophy') & (s.start_h < s[s.group == 'Control'].start_h.min())].end_h.max(), 2)))
order_df = pd.DataFrame(order_rows)
order_df.to_csv(OUT / 'S18_session_order_summary.csv', index=False)
KEY['sessions_all_exercised_first'] = int(order_df.all_exercised_first.sum())
KEY['exception'] = 'W6: exercised mouse 5 (P_A_4) recorded last, after all controls'
# how stable was each mouse's slot? (shift of median clock time from its own baseline)
post = sch[sch.week > 0]
KEY['slot_shift_h'] = {g: dict(median=float(post[post.group == g].shift_from_baseline_h.median()),
                               min=float(post[post.group == g].shift_from_baseline_h.min()),
                               max=float(post[post.group == g].shift_from_baseline_h.max()))
                       for g in ['Control', 'Hypertrophy']}
KEY['slot_shift_W5_h'] = {g: [float(x) for x in sch[(sch.week == 5) & (sch.group == g)].shift_from_baseline_h.round(2)]
                          for g in ['Control', 'Hypertrophy']}

# figure: when was each mouse recorded?
fig, ax = plt.subplots(figsize=(11, 5.2))
for _, r in sch.iterrows():
    y = r.week + (r.order_in_session - 5.5) * 0.06
    ax.plot([r.start_h, r.end_h], [y, y], color=GCOL[r.group], lw=4, solid_capstyle='butt')
    if r.mouse in (5, 6, 7):
        ax.text(r.end_h + 0.05, y, str(r.mouse), fontsize=7, va='center', color=GCOL[r.group])
ax.set_yticks(range(7)); ax.set_yticklabels(WKL); ax.invert_yaxis()
xt = np.arange(22, 33, 1)
ax.set_xticks(xt); ax.set_xticklabels([hhmm(x) for x in xt])
ax.set_xlabel('Clock time during the overnight session'); ax.set_ylabel('Session')
for g in ['Hypertrophy', 'Control']:
    ax.plot([], [], color=GCOL[g], lw=4, label=GNAME[g])
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False)
ax.set_title('Recording schedule: each bar is one mouse (labels: mice 5, 6, 7)')
savefig(fig, 'S18_recording_schedule')

# =================================================================== B. time-of-night association
# B1. Within a session, does HR drift as the ~30-min recording of one mouse proceeds? (settling after handling)
r2 = rec.copy()
r2['tc'] = r2.clock_h - r2.groupby(['mouse', 'week']).clock_h.transform('mean')
w_rows = []
for f, _, _ in FEATS:
    r2['yc'] = r2[f] - r2.groupby(['mouse', 'week'])[f].transform('mean')
    keys = list(r2.groupby(['mouse', 'week']).groups.keys())
    G = {k: r2.loc[idx, ['tc', 'yc']].values for k, idx in r2.groupby(['mouse', 'week']).groups.items()}

    def slope(ks):
        a = np.vstack([G[k] for k in ks])
        return np.sum(a[:, 0] * a[:, 1]) / np.sum(a[:, 0] ** 2)
    b0 = slope(keys)
    bs = [slope([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(B_BOOT)]
    for gname in ['Control', 'Hypertrophy']:
        kg = [k for k in keys if grp[k[0]] == gname]
        w_rows.append(dict(feature=f, scope=GNAME[gname], slope_per_h=slope(kg)))
    w_rows.append(dict(feature=f, scope='All mouse-sessions', slope_per_h=b0,
                       ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
within = pd.DataFrame(w_rows)
within.to_csv(OUT / 'S18_within_session_time_slopes.csv', index=False)
KEY['within_session_span_h_median'] = float(rec.groupby(['mouse', 'week']).clock_h.agg(lambda s: s.max() - s.min()).median())

# B2. Across sessions, does a mouse's HR depend on the clock time at which it was recorded that night?
mwt = mw[['mouse', 'group', 'week'] + [f'{f}_median' for f, _, _ in FEATS] + [f'{f}_delta' for f, _, _ in FEATS]].copy()
mwt = mwt.merge(sch[['mouse', 'week', 'median_h', 'order_in_session', 'shift_from_baseline_h']], on=['mouse', 'week'])


def fe_beta(d, f):
    """Fixed-effects slope of the mouse-week median on clock hour. Mouse effects absorb each mouse's own level,
    group x week effects absorb the training effect and any session effect, so the slope is estimated only from
    (i) differences in recording time between mice of the same group in the same session and (ii) changes in a
    mouse's recording time from session to session."""
    m = smf.ols(f'{f}_median ~ C(uid) + C(week):C(group) + median_h', data=d).fit()
    return m.params['median_h'], m


beta_rows, BETA = [], {}
for f, lab, unit in FEATS:
    d0 = mwt.assign(uid=mwt.mouse)
    b, m = fe_beta(d0, f)
    boots = []
    for _ in range(B_BOOT):          # cluster bootstrap: resample whole mice within each group
        pick = list(rng.choice(CONTROLS, 4)) + list(rng.choice(EXER, 6))
        d = pd.concat([mwt[mwt.mouse == mm].assign(uid=i) for i, mm in enumerate(pick)])
        try:
            boots.append(fe_beta(d, f)[0])
        except Exception:      # degenerate resample
            pass
    boots = np.array(boots)
    BETA[f] = dict(beta=b, lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5))
    beta_rows.append(dict(feature=lab, unit_per_hour=f'{unit}/h', beta_per_h=b, ols_se=m.bse['median_h'],
                          cluster_boot_ci_lo=BETA[f]['lo'], cluster_boot_ci_hi=BETA[f]['hi'], n_boot=len(boots)))
beta_df = pd.DataFrame(beta_rows)
beta_df.to_csv(OUT / 'S18_clock_time_fixed_effects.csv', index=False)

# B3. Re-test the group difference after removing the clock-time effect from each mouse's change score:
#     adjusted change = change from baseline - beta x (shift in recording time from baseline).
adj_rows = []
for f, lab, unit in FEATS:
    for variant, bval in (('unadjusted', 0.0), ('adjusted (beta point estimate)', BETA[f]['beta']),
                          ('adjusted (beta lower CI)', BETA[f]['lo']), ('adjusted (beta upper CI)', BETA[f]['hi'])):
        ps, rows_v = [], []
        for w in WEEKS:
            d = mwt[mwt.week == w].set_index('mouse').loc[MICE]
            y = d[f'{f}_delta'].values - bval * d.shift_from_baseline_h.values
            isc = np.array([m in CONTROLS for m in MICE])
            diff, p, _ = exact_perm(y, isc)
            rows_v.append(dict(feature=lab, variant=variant, beta_used=bval, week=WKL[w], diff_ex_minus_ctrl=diff,
                               hedges_g=hedges_g(y[isc], y[~isc]), exact_p=p))
            ps.append(p)
        for r_, ph in zip(rows_v, holm(ps)):
            r_['holm_p_6wk'] = ph
        adj_rows += rows_v
adj = pd.DataFrame(adj_rows)
adj.to_csv(OUT / 'S18_time_adjusted_group_tests.csv', index=False)

# B4. Covariate (ANCOVA) version at W5 and W6: change ~ group + clock hour (or order). Shows how strongly
#     group and recording time are entangled (they cannot be separated statistically).
anc_rows = []
for w in (5, 6):
    d = mwt[mwt.week == w].copy()
    d['ex'] = (d.group == 'Hypertrophy').astype(int)
    for cov in ('median_h', 'order_in_session'):
        r_pb = stats.pearsonr(d.ex, d[cov])[0]
        for f, lab, unit in FEATS:
            m = smf.ols(f'{f}_delta ~ ex + {cov}', data=d).fit()
            m0 = smf.ols(f'{f}_delta ~ ex', data=d).fit()
            anc_rows.append(dict(week=WKL[w], feature=lab, covariate=cov, r_group_covariate=r_pb,
                                 vif=1 / (1 - r_pb ** 2), group_effect_unadjusted=m0.params['ex'],
                                 se_unadjusted=m0.bse['ex'], group_effect_adjusted=m.params['ex'],
                                 se_adjusted=m.bse['ex'], covariate_coef=m.params[cov], covariate_se=m.bse[cov]))
anc = pd.DataFrame(anc_rows)
anc.to_csv(OUT / 'S18_ancova_group_plus_time.csv', index=False)

# B5. Matched time windows: within each session, do the two groups' recording windows overlap at all?
ov_rows = []
for w in range(7):
    s = sch[sch.week == w]
    e, c = s[s.group == 'Hypertrophy'], s[s.group == 'Control']
    overl = [(int(a.mouse), int(b.mouse)) for _, a in e.iterrows() for _, b in c.iterrows()
             if min(a.end_h, b.end_h) - max(a.start_h, b.start_h) > 0]
    later_ex = e[e.start_h > c.start_h.min()]
    ov_rows.append(dict(week=WKL[w], overlapping_pairs=len(overl),
                        exercised_mice_recorded_after_first_control=','.join(map(str, later_ex.mouse.tolist())) or 'none'))
ov = pd.DataFrame(ov_rows)
ov.to_csv(OUT / 'S18_matched_window_overlap.csv', index=False)
# the one natural experiment: mouse 5 at W6 was recorded after every control
m5 = mwt[(mwt.mouse == 5) & (mwt.week == 6)].iloc[0]
c6 = mwt[(mwt.week == 6) & (mwt.group == 'Control')]
KEY['W6_mouse5'] = dict(clock=hhmm(m5.median_h), shift_h=float(m5.shift_from_baseline_h), dHR=float(m5.HR_delta),
                        control_dHR=[float(x) for x in c6.sort_values('mouse').HR_delta],
                        dlogHRV=float(m5.log_HRV_delta),
                        control_dlogHRV=[float(x) for x in c6.sort_values('mouse').log_HRV_delta])
# boundary mice: 6 is the last exercised mouse and 7 the first control in every session except W6
def boundary(w):
    """In session w: the last exercised mouse recorded before the first control, and the first control."""
    s_ = sch[sch.week == w]
    first_c = s_[s_.group == 'Control'].sort_values('start_h').iloc[0]
    before = s_[(s_.group == 'Hypertrophy') & (s_.start_h < first_c.start_h)].sort_values('start_h')
    return int(before.mouse.iloc[-1]), int(first_c.mouse)


bnds = [boundary(w) for w in range(7)]
KEY['mouse6_last_exercised_before_controls_sessions'] = int(sum(b[0] == 6 for b in bnds))
KEY['mouse7_first_control_sessions'] = int(sum(b[1] == 7 for b in bnds))

# B6. Within each group, is a later slot associated with a bigger change? (Spearman, exact for n = 4 / 6)
wg_rows = []
for w in (4, 5, 6):
    for gname, ids in (('Control', CONTROLS), ('Hypertrophy', EXER)):
        d = mwt[(mwt.week == w) & (mwt.mouse.isin(ids))]
        for f, lab, unit in FEATS:
            rho = stats.spearmanr(d.order_in_session, d[f'{f}_delta'])[0]
            perms = [stats.spearmanr(np.array(p_), d[f'{f}_delta'])[0]
                     for p_ in itertools.permutations(d.order_in_session.values)]
            pval = np.mean(np.abs(perms) >= abs(rho) - 1e-9)
            wg_rows.append(dict(week=WKL[w], group=GNAME[gname], feature=lab, spearman_rho_order_vs_change=rho,
                                exact_p=pval, n=len(d)))
wgo = pd.DataFrame(wg_rows)
wgo.to_csv(OUT / 'S18_within_group_order_vs_change.csv', index=False)

# =================================================================== C. why did control HR rise?
DAYS = np.array([0, 5, 14, 19, 26, 33, 40], float)
traj = mw.pivot(index='mouse', columns='week', values='HR_median')
traj.columns = WKL
traj.insert(0, 'group', traj.index.map(grp).map(GNAME))
traj.to_csv(OUT / 'S18_HR_trajectories_per_mouse.csv')


def shape_fit(y):
    """Compare a straight line in days with a single step (best split) for one 7-point series."""
    n = len(y)
    A = np.c_[np.ones(n), DAYS]
    sse_lin = np.sum((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2)
    best = None
    for k in range(1, n):                           # step after session k-1
        sse = np.sum((y[:k] - y[:k].mean()) ** 2) + np.sum((y[k:] - y[k:].mean()) ** 2)
        if best is None or sse < best[0]:
            best = (sse, k)
    sse_flat = np.sum((y - y.mean()) ** 2)
    return dict(aicc_flat=aicc(sse_flat, n, 2), aicc_linear=aicc(sse_lin, n, 3), aicc_step=aicc(best[0], n, 4),
                step_after=WKL[best[1] - 1], slope_bpm_per_day=np.linalg.lstsq(A, y, rcond=None)[0][1],
                r2_linear=1 - sse_lin / sse_flat, r2_step=1 - best[0] / sse_flat)


shape_rows = []
for m in MICE:
    y = traj.loc[m, WKL].values.astype(float)
    s = shape_fit(y)
    s.update(mouse=m, group=GNAME[grp[m]], HR_base=y[0], HR_W5=y[5], HR_W6=y[6])
    shape_rows.append(s)
for gname in ['Control', 'Hypertrophy']:
    y = traj[traj.group == GNAME[gname]][WKL].mean().values.astype(float)
    s = shape_fit(y)
    s.update(mouse='group mean', group=GNAME[gname], HR_base=y[0], HR_W5=y[5], HR_W6=y[6])
    shape_rows.append(s)
shape = pd.DataFrame(shape_rows)
shape['preferred_shape'] = shape[['aicc_flat', 'aicc_linear', 'aicc_step']].idxmin(axis=1).str.replace('aicc_', '')
shape.to_csv(OUT / 'S18_HR_trajectory_shape.csv', index=False)

# artefact indicators by group x session
rall['dt'] = pd.to_datetime(rall.date + ' ' + rall.time, errors='coerce')
rec['HR_from_RR'] = 60000.0 / rec.RR
rec['hr_rr_mismatch_pct'] = 100 * (rec.HR - rec.HR_from_RR).abs() / rec.HR
art = []
for w in range(7):
    for gname in ['Control', 'Hypertrophy']:
        s = rec[(rec.week == w) & (rec.group == gname)]
        a = rall[(rall.week == w) & (rall.group == gname)]
        mwg = s.groupby('mouse')
        art.append(dict(session=WKL[w], group=GNAME[gname],
                        HR_mean_of_mouse_medians=mwg.HR.median().mean(),
                        within_mouse_HR_IQR=mwg.HR.agg(lambda x: x.quantile(.75) - x.quantile(.25)).mean(),
                        R_amp_raw_mV=mwg.R_amplitude.median().mean(),
                        SR_amp_raw_mV=mwg.SR_amplitude.median().mean(),
                        beats_per_segment_N=mwg.N.median().mean(),
                        segments_per_mouse=mwg.size().mean(),
                        pct_segments_excluded_QC=100 * a.exclude.mean(),
                        pct_segments_HR_over_800=100 * (s.HR > 800).mean(),
                        max_segment_HR=s.HR.max(),
                        HR_vs_60000_over_RR_mismatch_pct_median=s.hr_rr_mismatch_pct.median(),
                        QT_raw_ms=mwg.QT.median().mean(), QT_RRcorr_ms=mwg.QT_RRcorr.median().mean()))
artdf = pd.DataFrame(art)
artdf.to_csv(OUT / 'S18_artefact_indicators_by_session.csv', index=False)

# does the HR change in controls track an amplitude (gain) change? (control mouse-weeks, change from baseline)
cm = mw[(mw.group == 'Control') & (mw.week > 0)]
KEY['control_corr_dHR_dRamp_raw'] = float(stats.spearmanr(cm.HR_delta, cm.R_amplitude_delta)[0])
KEY['control_corr_dHR_dN'] = float(stats.spearmanr(cm.HR_delta, cm.N_delta)[0]) if 'N_delta' in cm else None
# repolarisation follows rate in controls (a real rate change shortens QT; a counting artefact would not)
cw5 = mw[(mw.group == 'Control') & (mw.week == 5)]
KEY['control_W5_dQT_raw_ms'] = [float(x) for x in cw5.sort_values('mouse').QT_delta.round(2)]
KEY['control_W5_dQT_RRcorr_ms'] = [float(x) for x in cw5.sort_values('mouse').QT_RRcorr_delta.round(2)]
KEY['control_W5_dRR_ms'] = [float(x) for x in cw5.sort_values('mouse').RR_delta.round(2)]
KEY['control_W5_dHR'] = [float(x) for x in cw5.sort_values('mouse').HR_delta.round(1)]

# within-session settling: first third vs last third of each mouse's segments
st_rows = []
for (m, w), s in rec.sort_values('clock_h').groupby(['mouse', 'week']):
    k = max(1, len(s) // 3)
    st_rows.append(dict(mouse=m, week=w, group=GNAME[grp[m]], HR_first_third=s.HR.iloc[:k].median(),
                        HR_last_third=s.HR.iloc[-k:].median()))
settle = pd.DataFrame(st_rows)
settle['drop_bpm'] = settle.HR_first_third - settle.HR_last_third
settle.to_csv(OUT / 'S18_within_session_settling.csv', index=False)
KEY['settling_drop_bpm_by_group_week'] = settle.groupby(['group', 'week']).drop_bpm.mean().round(1).unstack().to_dict()

# figure: HR trajectory of every mouse, plus two artefact indicators
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
ax = axs[0]
for m in MICE:
    g = grp[m]
    ax.plot(range(7), traj.loc[m, WKL].values, color=GCOL[g], lw=1.3, alpha=.6, marker='o', ms=3)
    ax.text(6.1, traj.loc[m, 'W6'], str(m), fontsize=8, color=GCOL[g], va='center')
for g in ['Control', 'Hypertrophy']:
    ax.plot(range(7), traj[traj.group == GNAME[g]][WKL].mean().values, color=GCOL[g], lw=3.2, label=GNAME[g])
ax.set_xticks(range(7)); ax.set_xticklabels(WKL); ax.set_ylabel('HR, mouse-session median (bpm)')
ax.set_title('A. HR of every mouse (thick = group mean)', fontsize=11.5); ax.legend(frameon=False, fontsize=9)
for ax, col, ylab, ttl in ((axs[1], 'R_amp_raw_mV', 'Raw R amplitude (mV)', 'B. Raw R amplitude (gain check)'),
                           (axs[2], 'beats_per_segment_N', 'Beats per analysed segment (N)', 'C. Beats per segment')):
    for g in ['Control', 'Hypertrophy']:
        s = artdf[artdf.group == GNAME[g]]
        ax.plot(range(7), s[col].values, color=GCOL[g], lw=2.4, marker='o', label=GNAME[g])
    ax.set_xticks(range(7)); ax.set_xticklabels(WKL); ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=11.5)
fig.tight_layout()
savefig(fig, 'S18_control_HR_rise_checks')

# =================================================================== D. mice 6 and 7: sensitivity of the W5 result
SCEN = [('All 10 mice (primary)', []), ('Without mouse 6', [6]), ('Without mouse 7', [7]),
        ('Without mice 6 and 7', [6, 7])]
sens_rows = []
for f, lab, unit in FEATS:
    for sname, drop in SCEN:
        keep = [m for m in MICE if m not in drop]
        isc = np.array([m in CONTROLS for m in keep])
        ps, rows_s = [], []
        for w in WEEKS:
            y = mw[mw.week == w].set_index('mouse').loc[keep, f'{f}_delta'].values
            diff, p, nrel = exact_perm(y, isc)
            rows_s.append(dict(feature=lab, scenario=sname, week=WKL[w], n_control=int(isc.sum()),
                               n_exercised=int((~isc).sum()), relabellings=nrel, min_possible_p=1 / nrel,
                               diff_ex_minus_ctrl=diff, hedges_g=hedges_g(y[isc], y[~isc]), exact_p=p))
            ps.append(p)
        for r_, ph in zip(rows_s, holm(ps)):
            r_['holm_p_6wk'] = ph
        sens_rows += rows_s
    # rank-based and median-based versions on all 10 mice (W5 only)
    y = mw[mw.week == 5].set_index('mouse').loc[MICE, f'{f}_delta'].values
    isc = np.array([m in CONTROLS for m in MICE])
    u = stats.mannwhitneyu(y[~isc], y[isc], alternative='two-sided', method='exact')
    md, pmd = exact_perm_median(y, isc)
    sens_rows.append(dict(feature=lab, scenario='All 10, exact Mann–Whitney', week='W5', n_control=4, n_exercised=6,
                          relabellings=210, min_possible_p=2 / 210, diff_ex_minus_ctrl=np.nan, hedges_g=np.nan,
                          exact_p=u.pvalue))
    sens_rows.append(dict(feature=lab, scenario='All 10, difference in medians', week='W5', n_control=4,
                          n_exercised=6, relabellings=210, min_possible_p=1 / 210, diff_ex_minus_ctrl=md,
                          hedges_g=np.nan, exact_p=pmd))
    # leave-one-mouse-out influence (every mouse, so that 6 and 7 are seen in context)
    for m in MICE:
        keep = [k for k in MICE if k != m]
        isc = np.array([k in CONTROLS for k in keep])
        y = mw[mw.week == 5].set_index('mouse').loc[keep, f'{f}_delta'].values
        diff, p, nrel = exact_perm(y, isc)
        sens_rows.append(dict(feature=lab, scenario=f'Leave out mouse {m}', week='W5', n_control=int(isc.sum()),
                              n_exercised=int((~isc).sum()), relabellings=nrel, min_possible_p=1 / nrel,
                              diff_ex_minus_ctrl=diff, hedges_g=hedges_g(y[isc], y[~isc]), exact_p=p))
sens = pd.DataFrame(sens_rows)
sens.to_csv(OUT / 'S18_mice6_7_sensitivity.csv', index=False)

# figure: Hedges g at W5 under each scenario
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
order = [s for s, _ in SCEN] + [f'Leave out mouse {m}' for m in MICE]
for ax, (f, lab, unit) in zip(axs, FEATS):
    s = sens[(sens.feature == lab) & (sens.week == 'W5') & sens.scenario.isin(order)].set_index('scenario').loc[order]
    yy = np.arange(len(order))[::-1]
    cols = [WINE if ('6' in sc or '7' in sc) else GREY for sc in order]
    ax.scatter(s.hedges_g, yy, c=cols, s=36, zorder=3)
    for yv, (_, r_) in zip(yy, s.iterrows()):
        ax.text(r_.hedges_g, yv + 0.32, f'p={r_.exact_p:.3f}', fontsize=7, ha='center', color='#333333')
    ax.axvline(0, color='k', lw=.8)
    ax.set_title(f'{lab}: Week-5 change', fontsize=11.5); ax.set_xlabel('Hedges g (Exercise-trained − Control)')
    ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=8.5)
fig.suptitle('Sensitivity of the Week-5 result to the two atypical mice (6 = exercised, 7 = control)', y=1.02)
fig.tight_layout()
savefig(fig, 'S18_mice6_7_sensitivity')

# ------------------------------------------------------------------ key numbers for the summary/report
def pick(df, **kw):
    s = df
    for k, v in kw.items():
        s = s[s[k] == v]
    return s.iloc[0]


for f, lab, unit in FEATS:
    for w in ('W5', 'W6'):
        KEY[f'adj_{f}_{w}'] = {v: dict(diff=float(pick(adj, feature=lab, variant=v, week=w).diff_ex_minus_ctrl),
                                       g=float(pick(adj, feature=lab, variant=v, week=w).hedges_g),
                                       p=float(pick(adj, feature=lab, variant=v, week=w).exact_p),
                                       holm=float(pick(adj, feature=lab, variant=v, week=w).holm_p_6wk))
                               for v in adj.variant.unique()}
    KEY[f'beta_{f}'] = {k: float(v) for k, v in BETA[f].items()}
    KEY[f'sens_{f}_W5'] = {s: dict(g=float(pick(sens, feature=lab, scenario=s, week='W5').hedges_g),
                                   p=float(pick(sens, feature=lab, scenario=s, week='W5').exact_p),
                                   holm=float(pick(sens, feature=lab, scenario=s, week='W5').get('holm_p_6wk', np.nan)),
                                   min_p=float(pick(sens, feature=lab, scenario=s, week='W5').min_possible_p))
                           for s, _ in SCEN}
    loo = sens[(sens.feature == lab) & sens.scenario.str.startswith('Leave out')]
    KEY[f'loo_{f}_W5'] = dict(p_max=float(loo.exact_p.max()), p_min=float(loo.exact_p.min()),
                              worst=str(loo.loc[loo.exact_p.idxmax(), 'scenario']),
                              g_range=[float(loo.hedges_g.min()), float(loo.hedges_g.max())])
    KEY[f'mwu_{f}_W5'] = float(pick(sens, feature=lab, scenario='All 10, exact Mann–Whitney').exact_p)
    KEY[f'median_{f}_W5'] = float(pick(sens, feature=lab, scenario='All 10, difference in medians').exact_p)
KEY['within_session_slope_HR'] = {r_.scope: float(r_.slope_per_h) for _, r_ in within[within.feature == 'HR'].iterrows()}
KEY['within_session_slope_HR_ci'] = [float(within[(within.feature == 'HR') & (within.scope == 'All mouse-sessions')].ci_lo.iloc[0]),
                                     float(within[(within.feature == 'HR') & (within.scope == 'All mouse-sessions')].ci_hi.iloc[0])]
KEY['ancova_W5'] = anc[anc.week == 'W5'].round(4).to_dict('records')
KEY['shape'] = shape[['mouse', 'group', 'preferred_shape', 'step_after', 'slope_bpm_per_day', 'r2_linear', 'r2_step']].round(3).to_dict('records')
KEY['artefact'] = artdf.round(3).to_dict('records')
json.dump(KEY, open(OUT / 'key_numbers.json', 'w'), indent=1, default=float)
print('stage18 done')
