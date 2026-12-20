# PLAIN-ENGLISH SUMMARY: PROTOCOL. Extracts the treadmill protocol from its PDF into tables (no value typed by hand) and draws the protocol figure.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 12 / Phase 2: extract the treadmill running protocol from the supplied PDF (read-only) into a
machine-readable per-stage / per-day table, and draw the protocol figure S12_protocol_schedule.

Source: 00_New_Source_Inputs/Exercise training protocol for Physiological Cardiac Hypertrophy via treadmill.pdf
Text is taken with `pdftotext -layout` and parsed with regular expressions (no value is typed by hand).

Duration-summing assumption (stated in PROTOCOL.md):
  PRIMARY  : each "for N min" stage duration already INCLUDES its "(5 min acceleration)" ramp; the initial
             "0 m/min (x min)" period is added. Session length = 0-m/min period + sum of stage durations.
  ALTERNATIVE (upper bound): the 5-min acceleration is ADDITIONAL to each stage's "for N min".
"""
import os, re, subprocess, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
PDF = os.path.join(ROOT, '00_New_Source_Inputs',
                   'Exercise training protocol for Physiological Cardiac Hypertrophy via treadmill.pdf')
OUT = os.path.join(ROOT, '11_Experimental_Validation')
FIG = os.path.join(ROOT, '07_Graphs_and_Figures')

txt = subprocess.run(['pdftotext', '-layout', PDF, '-'], capture_output=True, text=True, check=True).stdout
flat = re.sub(r'\s+', ' ', txt)  # join wrapped lines

# split into blocks: Familiarization Day k / Week k
blocks = re.split(r'(Familiarization Day \d+:|Week \d+:)', flat)
items = []
for i in range(1, len(blocks), 2):
    items.append((blocks[i].rstrip(':'), blocks[i + 1]))

stage_rx = re.compile(r'speed increased from (\d+)-(\d+) m/min \((\d+) min acceleration\) for (\d+) min', re.I)
rest_rx = re.compile(r'0 m/min \((\d+) min\)')
elev_rx = re.compile(r'(\d+)° elevation')
cur_rx = re.compile(r'Current stimulus: ([\d.]+)-([\d.]+) mA')

rows, days = [], []
for label, body in items:
    kind = 'Familiarisation' if label.startswith('Famil') else 'Training'
    num = int(re.search(r'\d+', label).group())
    short = f'Fam D{num}' if kind == 'Familiarisation' else f'W{num}'
    cur = cur_rx.search(body)
    cur_lo, cur_hi = float(cur.group(1)), float(cur.group(2))
    rest = int(rest_rx.search(body).group(1))
    stages = list(stage_rx.finditer(body))
    if kind == 'Familiarisation':
        # one elevation statement for the whole day
        elevs = [int(elev_rx.search(body).group(1))] * len(stages)
        elev_note = 'single elevation statement for the whole day'
    else:
        # each training stage sentence ends with its own elevation; take the elevation that follows each stage
        elevs = []
        for m in stages:
            e = elev_rx.search(body, m.end())
            elevs.append(int(e.group(1)))
        elev_note = 'elevation stated per stage'
    rows.append(dict(session=short, kind=kind, number=num, stage=0, speed_lo_m_min=0, speed_hi_m_min=0,
                     accel_min=0, stage_duration_min=rest, incline_deg=(elevs[0] if kind == 'Familiarisation' else 0),
                     current_lo_mA=cur_lo, current_hi_mA=cur_hi,
                     verbatim=f'0 m/min ({rest} min)', note='stationary belt period at start of session'))
    for k, (m, e) in enumerate(zip(stages, elevs), 1):
        rows.append(dict(session=short, kind=kind, number=num, stage=k,
                         speed_lo_m_min=int(m.group(1)), speed_hi_m_min=int(m.group(2)),
                         accel_min=int(m.group(3)), stage_duration_min=int(m.group(4)), incline_deg=e,
                         current_lo_mA=cur_lo, current_hi_mA=cur_hi, verbatim=m.group(0) + f' ... {e}° elevation',
                         note=elev_note))
st = pd.DataFrame(rows)
# cumulative timeline under the PRIMARY assumption
st['t_start_min'] = st.groupby('session').stage_duration_min.cumsum() - st.stage_duration_min
st['t_end_min'] = st.t_start_min + st.stage_duration_min
st.to_csv(os.path.join(OUT, 'protocol_stages_long.csv'), index=False)

order = [s for s in st.session.unique()]
per = []
for s in order:
    d = st[st.session == s]
    run = d[d.stage > 0]
    per.append(dict(
        session=s, kind=d.kind.iloc[0],
        n_running_stages=len(run),
        initial_0_m_min_min=int(d[d.stage == 0].stage_duration_min.iloc[0]),
        stages=' | '.join(f'{a}-{b} m/min {t} min {e}°' for a, b, t, e in
                          zip(run.speed_lo_m_min, run.speed_hi_m_min, run.stage_duration_min, run.incline_deg)),
        running_time_min=int(run.stage_duration_min.sum()),
        total_listed_duration_min_PRIMARY=int(d.stage_duration_min.sum()),
        total_duration_min_ALT_accel_additional=int(d.stage_duration_min.sum() + run.accel_min.sum()),
        min_speed_m_min=int(run.speed_lo_m_min.min()), max_speed_m_min=int(run.speed_hi_m_min.max()),
        min_incline_deg=int(run.incline_deg.min()), max_incline_deg=int(run.incline_deg.max()),
        current_mA=f'{d.current_lo_mA.iloc[0]:g}-{d.current_hi_mA.iloc[0]:g}',
        current_lo_mA=d.current_lo_mA.iloc[0], current_hi_mA=d.current_hi_mA.iloc[0],
        # nominal distance if belt ran at mid-point of each stage's range for the full stage duration (illustrative only)
        nominal_distance_m_midspeed=float(((run.speed_lo_m_min + run.speed_hi_m_min) / 2 * run.stage_duration_min).sum()),
    ))
per = pd.DataFrame(per)
per.to_csv(os.path.join(OUT, 'protocol_weekly_schedule.csv'), index=False)
print(per.drop(columns=['stages']).to_string())

# ------------------------------------------------------------------ protocol as performed (only ECG session dates exist)
rc = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'recordings_clean.csv'))
rc['date'] = pd.to_datetime(rc.date)
t0 = rc[rc.week == 0].date.min()
perf = rc.groupby('week').date.agg(['min', 'max']).reset_index()
perf['session'] = perf.week.map(lambda w: 'Baseline' if w == 0 else f'W{w}')
perf['first_day_from_baseline'] = (perf['min'] - t0).dt.days
perf['last_day_from_baseline'] = (perf['max'] - t0).dt.days
perf['days_since_previous_session'] = perf.first_day_from_baseline.diff()
perf['n_mice'] = rc.groupby('week').mouse.nunique().values
perf['min'] = perf['min'].dt.date.astype(str); perf['max'] = perf['max'].dt.date.astype(str)
perf = perf.rename(columns={'min': 'first_date', 'max': 'last_date'})
perf.to_csv(os.path.join(OUT, 'protocol_performed_timeline_ECG_dates.csv'), index=False)
print(perf.to_string())
# HW-sheet date: two possible readings, compared with the ECG timeline
for lab, dt in [('DD/MM/YYYY', pd.Timestamp('2026-09-03')), ('MM/DD/YYYY', pd.Timestamp('2026-03-09'))]:
    print('HW sheet date', lab, dt.date(), 'days relative to first baseline ECG:', (dt - t0).days,
          '; relative to last W6 ECG:', (dt - pd.to_datetime(rc[rc.week == 6].date.max())).days)

# ------------------------------------------------------------------ figure
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13})
EX, NEU, EMPH = '#168BA8', '#6B7280', '#7A1F2B'
fig = plt.figure(figsize=(13, 7.2), dpi=200)
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.28)

# Panel A: weekly progression summary
ax = fig.add_subplot(gs[0])
x = np.arange(len(per))
ax.fill_between(x, per.min_speed_m_min, per.max_speed_m_min, color=EX, alpha=0.18, lw=0,
                label='speed range of running stages')
ax.plot(x, per.max_speed_m_min, '-o', color=EX, lw=2.2, ms=6, label='maximum speed')
for xi, v in zip(x, per.max_speed_m_min):
    ax.text(xi, v + 0.9, f'{v}', ha='center', va='bottom', fontsize=9.5, color=EX, fontweight='bold')
ax.set_ylabel('Belt speed (m/min)')
ax.set_ylim(0, 34)
ax2 = ax.twinx()
ax2.bar(x, per.max_incline_deg, width=0.55, color=NEU, alpha=0.28, zorder=0, label='maximum incline')
ax2.set_ylim(0, 45)
ax2.set_ylabel('Maximum incline (°)', color=NEU)
ax2.tick_params(axis='y', colors=NEU)
for xi, v in zip(x, per.max_incline_deg):
    ax2.text(xi, v + 0.5, f'{v}°', ha='center', va='bottom', fontsize=8.5, color=NEU)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
ax.set_xticks(x); ax.set_xticklabels([s.replace('Fam D', 'Fam\nD') for s in per.session])
ax.set_xlim(-0.6, len(per) - 0.4)
# current + duration annotations in a strip above
for xi, c, dmin in zip(x, per.current_mA, per.total_listed_duration_min_PRIMARY):
    ax.text(xi, 31.6, c, ha='center', va='center', fontsize=8, color=EMPH, rotation=0)
    ax.text(xi, 29.2, f'{dmin}', ha='center', va='center', fontsize=8.5, color='black')
ax.text(-0.55, 33.4, 'stimulus current (mA)', fontsize=8.5, color=EMPH, ha='left', va='center')
ax.text(-0.55, 27.6, 'total listed duration (min)*', fontsize=8.5, color='black', ha='left', va='center')
ax.axvline(2.5, color=NEU, lw=0.8, ls=':', ymax=0.28)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='upper left', bbox_to_anchor=(0.0, 0.74), fontsize=8.5, frameon=True, framealpha=0.9, edgecolor='none')
ax.set_title('A  Progression: familiarisation → 6 training weeks', loc='left', fontsize=12)

# Panel B: within-session stage maps
axb = fig.add_subplot(gs[1])
cmap = plt.get_cmap('GnBu')
for i, s in enumerate(order):
    d = st[st.session == s]
    y = len(order) - 1 - i
    for _, r in d.iterrows():
        if r.stage == 0:
            fc, tc = '#E5E7EB', NEU
            lab = '0'
        else:
            fc = cmap(0.25 + 0.7 * r.speed_hi_m_min / 25)
            tc = 'white' if r.speed_hi_m_min >= 15 else 'black'
            lab = f'{r.speed_lo_m_min}–{r.speed_hi_m_min}'
        axb.add_patch(Rectangle((r.t_start_min, y - 0.38), r.stage_duration_min, 0.76, fc=fc, ec='white', lw=1.2))
        if r.stage_duration_min >= 10:
            axb.text(r.t_start_min + r.stage_duration_min / 2, y + 0.1, lab, ha='center', va='center', fontsize=7.6, color=tc)
            axb.text(r.t_start_min + r.stage_duration_min / 2, y - 0.2, f'{r.incline_deg}°', ha='center', va='center',
                     fontsize=6.8, color=tc)
        else:
            axb.text(r.t_start_min + r.stage_duration_min / 2, y, lab, ha='center', va='center', fontsize=7, color=tc)
    tot = d.stage_duration_min.sum()
    axb.text(tot + 1.2, y, f'{tot} min', va='center', fontsize=8.5)
axb.set_yticks(range(len(order))); axb.set_yticklabels(order[::-1])
axb.set_xlim(0, 108); axb.set_ylim(-0.6, len(order) - 0.4)
axb.set_xlabel('Time within session (min; stage durations summed*)')
axb.axhline(len(order) - 3.5, color=NEU, lw=0.8, ls=':')
for sp in ['top', 'right']:
    axb.spines[sp].set_visible(False)
axb.set_title('B  Stage map per session (speed range m/min; incline °)', loc='left', fontsize=12)
sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([cmap(0.25 + 0.7 * v / 25) for v in np.linspace(0, 25, 256)]),
                           norm=plt.Normalize(0, 25))
cb = fig.colorbar(sm, ax=axb, fraction=0.03, pad=0.01)
cb.set_label('Upper speed of stage (m/min)', fontsize=9, labelpad=2)
fig.text(0.01, 0.01,
         '*Assumption: each "for N min" stage time includes its 5-min acceleration; the initial 0 m/min period is added. '
         'If the acceleration were additional, W1–W6 would be 20–40 min longer.\nSource: supplied protocol PDF (3 pp.). '
         'Sessions/week, rest days, cool-down and stopping criteria are not specified.',
         fontsize=7.8, color=NEU)
fig.suptitle('Treadmill running protocol as planned (exercise-trained group)', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.subplots_adjust(left=0.06, right=0.95, top=0.88, bottom=0.14)
for ext in ['png', 'svg']:
    fig.savefig(os.path.join(FIG, f'S12_protocol_schedule.{ext}'), dpi=200, facecolor='white')
print('saved')
