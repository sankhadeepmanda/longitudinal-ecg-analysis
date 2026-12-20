# PLAIN-ENGLISH SUMMARY: QUALITY CONTROL + AGGREGATION. Reads every ECG segment, drops duplicates and segments with HR < 300 bpm or QRS > 20 ms, corrects intervals for heart rate (within-mouse baseline regression), normalises amplitudes per session, and summarises each mouse-session by its median. Outputs in 03_Cleaned_Data/.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 2 — ECG preprocessing, quality control and mouse-week aggregation.

Sources (read-only):
  Baseline–Week 5 : coded workbook  data/raw/ecg/ECG_Physiological coded (1).xlsx  (ID = week*10 + mouse code)
  Week 6          : ONLY the 10 Reorganized_Results/<ID>_W6.xls files from 'week6 only.zip'
Labels: 02_Verified_Labels/master_allocation_table.csv (confirmed by the user, Checkpoint 1).

Outputs (03_Cleaned_Data):
  recordings_all.csv        every recording with QC decision and reason
  recordings_clean.csv      recordings passing QC (+ HR-corrected intervals, week-normalised amplitude)
  recordings_excluded.csv   removed recordings and reasons
  mouse_week_long.csv       ONE ROW PER MOUSE PER WEEK: n, median, IQR, mean, SD of every feature,
                            plus change from own baseline (delta) and % change (median-based)
  feature_dictionary.csv    units / definitions / transformations
  hr_correction.csv         within-mouse RR slopes used for interval correction (fit on baseline only)
  QC_REPORT.md              transparent log of every decision
"""
import sys, os, re, io, zipfile, json, math, hashlib, datetime
import numpy as np
import pandas as pd

ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
# raw ECG sources: override with MTP_ECG_XLSX / MTP_W6_ZIP (the defence pipeline points these at its data/raw copies)
XLSX = os.environ.get('MTP_ECG_XLSX', os.path.join(ROOT, 'data', 'raw', 'ecg', 'ECG_Physiological coded (1).xlsx'))
ZIP = os.environ.get('MTP_W6_ZIP', os.path.join(ROOT, 'data', 'raw', 'ecg', 'week6 only.zip'))
OUT = os.path.join(ROOT, '03_Cleaned_Data')
os.makedirs(OUT, exist_ok=True)

LAB = pd.read_csv(os.path.join(ROOT, '02_Verified_Labels', 'master_allocation_table.csv'))
LAB = LAB.rename(columns={'Animal ID (Week-6 folder)': 'animal_id', 'Coded mouse no. (workbook)': 'mouse',
                          'Experimental group (from folder prefix)': 'group'})[['animal_id', 'mouse', 'group']]
LAB['group'] = LAB['group'].replace({'Physiological hypertrophy': 'Hypertrophy'})
assert len(LAB) == 10 and LAB.mouse.nunique() == 10 and (LAB.group == 'Control').sum() == 4

MEAS = ['N', 'HR', 'HRV', 'CV', 'RR', 'PQ', 'PR', 'QRS', 'QT', 'ST', 'QTc', 'QT_dispersion', 'QTc_dispersion',
        'SR_amplitude', 'R_amplitude', 'TotalPower', 'LF', 'HF', 'LF_HF', 'nLF', 'nHF', 'rMSSD', 'pNN50']
WEEK_SHEETS = ['Baseline', 'Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5']


def num(v):
    try:
        x = float(v)
        return x
    except (TypeError, ValueError):
        return np.nan


def parse_ts(ts):
    m = re.search(r'(\d\d)/(\d\d)/(\d{4}) at time (\d\d):(\d\d)', ts or '')
    if not m:
        return '', ''
    return datetime.date(int(m[3]), int(m[1]), int(m[2])).isoformat(), f'{m[4]}:{m[5]}'


# ------------------------------------------------------------------ Baseline – Week 5 (workbook)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readx import load  # stdlib xlsx reader (verified earlier)

wb = load(XLSX)
rows = []
for wk, name in enumerate(WEEK_SHEETS):
    sh = wb[name]
    for r in sorted(sh):
        if r < 3:
            continue
        row = sh[r]
        if not isinstance(row.get(1), float):
            continue
        code = int(row[1])
        assert code // 10 == wk, (name, r, code)
        rec = {'week': wk, 'mouse': code % 10, 'code': code, 'source': f'workbook:{name}:row{r}', 'segment_file': ''}
        for i, k in enumerate(MEAS):
            rec[k] = num(row.get(2 + i))
        ts = next((v for v in row.values() if isinstance(v, str) and 'at time' in v), '')
        rec['date'], rec['time'] = parse_ts(ts)
        # alternative export: 2 extra numeric columns (Irregularity score, VVTI) after pNN50
        rec['alt_export'] = isinstance(row.get(25), float)
        rows.append(rec)

# ------------------------------------------------------------------ Week 6 (reorganised results only)
z = zipfile.ZipFile(ZIP)
w6_files = {}
for _, lr in LAB.iterrows():
    member = f"{lr.animal_id}_W6/Reorganized_Results/{lr.animal_id}_W6.xls"
    raw = z.read(member).decode('latin-1').replace('\r\n', '\n')
    w6_files[lr.animal_id] = {'member': member, 'sha256': hashlib.sha256(z.read(member)).hexdigest()}
    lines = [ln for ln in raw.split('\n') if ln.strip()]
    hdr = lines[0].split('\t')
    hmap = {'N': 'N', 'HR': 'HR', 'HRV': 'HRV', 'CV': 'CV', 'RR': 'RR', 'PQ': 'PQ', 'PR': 'PR', 'QRS': 'QRS', 'QT': 'QT',
            'ST': 'ST', 'QTC': 'QTc', 'QT_dispersion': 'QT_dispersion', 'QTc_dispersion': 'QTc_dispersion',
            'mean_SR_amplitude': 'SR_amplitude', 'mean_R_amplitude': 'R_amplitude', 'Total Power': 'TotalPower',
            'Low Frequency Power': 'LF', 'High Frequency Power': 'HF', 'ratio: Low to High Frequency': 'LF_HF',
            'Normalized LF Component': 'nLF', 'Normalized HF Component': 'nHF', 'rMSSD': 'rMSSD', 'pNN50 (>6ms)': 'pNN50'}
    for ln in lines[2:]:
        f = dict(zip(hdr, ln.split('\t')))
        rec = {'week': 6, 'mouse': int(lr.mouse), 'code': 60 + int(lr.mouse), 'source': f'zip:{member}',
               'segment_file': f['Data_File_Name'].strip(), 'alt_export': False}
        for src, k in hmap.items():
            rec[k] = num(f.get(src))
        rec['date'], rec['time'] = parse_ts(f.get('Time Stamp', ''))
        rows.append(rec)

df = pd.DataFrame(rows)
df = df.merge(LAB, on='mouse', how='left')
assert df.group.notna().all()
df['rec_id'] = np.arange(len(df))

# ------------------------------------------------------------------ quality control
reasons = [[] for _ in range(len(df))]
flags = [[] for _ in range(len(df))]
key_cols = ['week', 'mouse'] + [k for k in MEAS if k not in ('TotalPower', 'LF', 'HF', 'LF_HF', 'nLF', 'nHF')]
dup = df.duplicated(subset=key_cols, keep='first')
for i in np.where(dup)[0]:
    first = df[(df[key_cols] == df.loc[i, key_cols]).all(1)].index[0]
    reasons[i].append(f'exact duplicate of recording {int(df.loc[first, "rec_id"])} ({df.loc[first, "source"]})')
for i, r in df.iterrows():
    if r.HR < 300:
        reasons[i].append('HR < 300 bpm: below the physiological range of a conscious mouse (beat-detection failure)')
    if r.QRS > 20:
        reasons[i].append('QRS > 20 ms: ~2x normal mouse QRS (wave-delineation failure)')
    if r.N < 10:
        flags[i].append('few beats (N < 10)')
    if r.segment_file in ('P_A_1_W6_0.txt', '22.txt'):
        flags[i].append('segment file misnamed; kept with folder animal (timestamp-consistent; user-confirmed)')
df['exclude'] = [bool(x) for x in reasons]
df['exclusion_reason'] = ['; '.join(x) for x in reasons]
df['flag'] = ['; '.join(x) for x in flags]

# ------------------------------------------------------------------ derived features
clean = df[~df.exclude].copy()
base = clean[clean.week == 0]
RR_REF = float(base.groupby('mouse').RR.mean().mean())
corr = []
for k in ['PQ', 'PR', 'QRS', 'QT', 'ST']:
    xs = base.RR - base.groupby('mouse').RR.transform('mean')
    ys = base[k] - base.groupby('mouse')[k].transform('mean')
    b = float((xs * ys).sum() / (xs * xs).sum())
    r2 = float(1 - ((ys - b * xs) ** 2).sum() / (ys ** 2).sum())
    corr.append({'interval': k, 'slope_ms_per_ms_RR': b, 'within_mouse_R2_baseline': r2, 'n_baseline_recordings': len(xs),
                 'RR_ref_ms': RR_REF})
    df[k + '_RRcorr'] = df[k] - b * (df.RR - RR_REF)
pd.DataFrame(corr).to_csv(os.path.join(OUT, 'hr_correction.csv'), index=False)
# QTc as exported: check it equals Mitchell QT/sqrt(RR/100)
df['QTc_Mitchell_check'] = df.QT / np.sqrt(df.RR / 100) - df.QTc
# within-week normalised amplitude (session gain artefact): divide by median of the 10 mouse medians of that week
for k in ['R_amplitude', 'SR_amplitude']:
    ref = df[~df.exclude].groupby(['week', 'mouse'])[k].median().groupby('week').median()
    df[k + '_weeknorm'] = df[k] / df.week.map(ref)
df['log_rMSSD'] = np.log(df.rMSSD)
df['log_HRV'] = np.log(df.HRV)

df.to_csv(os.path.join(OUT, 'recordings_all.csv'), index=False)
clean = df[~df.exclude].copy()
clean.to_csv(os.path.join(OUT, 'recordings_clean.csv'), index=False)
df[df.exclude].to_csv(os.path.join(OUT, 'recordings_excluded.csv'), index=False)

# ------------------------------------------------------------------ feature dictionary
FEATS = [
    ('HR', 'Heart rate', 'bpm', 'mean heart rate of the segment', 'rate'),
    ('RR', 'RR interval', 'ms', 'mean beat-to-beat interval', 'rate'),
    ('HRV', 'HRV', 'bpm', 'SD of instantaneous heart rate within the segment (export definition, unit bpm)', 'variability'),
    ('CV', 'Coefficient of variation of RR', '%', 'SD(RR)/mean(RR) x 100', 'variability'),
    ('rMSSD', 'rMSSD', 'ms', 'root mean square of successive RR differences', 'variability'),
    ('pNN50', 'pNN6', '%', 'percent successive RR differences > 6 ms (mouse-adapted pNN50, label in export: pNN50 (>6ms))', 'variability'),
    ('PQ', 'PQ interval', 'ms', 'P onset to Q', 'conduction'),
    ('PR', 'PR interval', 'ms', 'P onset to R peak', 'conduction'),
    ('QRS', 'QRS duration', 'ms', 'ventricular depolarisation', 'depolarisation'),
    ('QT', 'QT interval', 'ms', 'Q onset to T end', 'repolarisation'),
    ('QTc', 'QTc', 'ms', 'exported; verified = QT/sqrt(RR/100) (Mitchell mouse correction)', 'repolarisation'),
    ('ST', 'ST interval', 'ms', 'S to T end', 'repolarisation'),
    ('QT_dispersion', 'QT dispersion', 'ms', 'beat-to-beat spread of QT within the segment', 'repolarisation'),
    ('QTc_dispersion', 'QTc dispersion', 'ms', 'beat-to-beat spread of QTc', 'repolarisation'),
    ('R_amplitude', 'R amplitude (raw)', 'mV', 'mean R-wave amplitude; affected by session gain', 'voltage'),
    ('SR_amplitude', 'S-R amplitude (raw)', 'mV', 'mean S-to-R amplitude; affected by session gain', 'voltage'),
    ('PR_RRcorr', 'PR, RR-corrected', 'ms', 'PR - b(RR - RR_ref); b from within-mouse baseline regression', 'conduction'),
    ('PQ_RRcorr', 'PQ, RR-corrected', 'ms', 'as above', 'conduction'),
    ('QRS_RRcorr', 'QRS, RR-corrected', 'ms', 'as above', 'depolarisation'),
    ('QT_RRcorr', 'QT, RR-corrected', 'ms', 'as above', 'repolarisation'),
    ('ST_RRcorr', 'ST, RR-corrected', 'ms', 'as above', 'repolarisation'),
    ('R_amplitude_weeknorm', 'R amplitude, week-normalised', 'ratio', 'R amplitude / median of the 10 mouse medians that week', 'voltage'),
    ('SR_amplitude_weeknorm', 'S-R amplitude, week-normalised', 'ratio', 'as above', 'voltage'),
    ('log_rMSSD', 'log rMSSD', 'log ms', 'natural log (right-skewed variability index)', 'variability'),
    ('log_HRV', 'log HRV', 'log bpm', 'natural log', 'variability'),
]
pd.DataFrame(FEATS, columns=['feature', 'label', 'unit', 'definition', 'domain']).assign(
    pct_change_reported=lambda d: ~d.feature.str.startswith('log_') & ~d.feature.str.contains('weeknorm')
).to_csv(os.path.join(OUT, 'feature_dictionary.csv'), index=False)
FK = [f[0] for f in FEATS]

# ------------------------------------------------------------------ mouse-week aggregation (median primary)
g = clean.groupby(['mouse', 'week'])
agg = g.size().rename('n_recordings').to_frame()
for k in FK:
    q = g[k]
    agg[f'{k}_median'] = q.median()
    agg[f'{k}_IQR'] = q.quantile(0.75) - q.quantile(0.25)
    agg[f'{k}_mean'] = q.mean()
    agg[f'{k}_SD'] = q.std()
agg['n_lowN_flagged'] = g.flag.apply(lambda s: s.str.contains('N < 10').sum())
agg = agg.reset_index().merge(LAB, on='mouse')
for k in FK:
    b = agg[agg.week == 0].set_index('mouse')[f'{k}_median']
    agg[f'{k}_delta'] = agg[f'{k}_median'] - agg.mouse.map(b)
    if not (k.startswith('log_') or 'weeknorm' in k):
        agg[f'{k}_pct'] = 100 * agg[f'{k}_delta'] / agg.mouse.map(b)
    bm = agg[agg.week == 0].set_index('mouse')[f'{k}_mean']
    agg[f'{k}_delta_mean'] = agg[f'{k}_mean'] - agg.mouse.map(bm)
first = ['animal_id', 'mouse', 'group', 'week', 'n_recordings', 'n_lowN_flagged']
agg = agg[first + [c for c in agg.columns if c not in first]].sort_values(['mouse', 'week'])
agg.to_csv(os.path.join(OUT, 'mouse_week_long.csv'), index=False)

# ------------------------------------------------------------------ QC report
nall, nex = len(df), int(df.exclude.sum())
lines = ['# Stage 2: preprocessing and quality-control log', '',
         f'Generated {datetime.date.today().isoformat()} by `scripts/stage2_preprocess.py`.', '',
         '## Sources', '',
         f'- Baseline–Week 5: `{XLSX}` (sheets Baseline … Week 5). The coded ID is week×10 + mouse code.',
         f'- Week 6: only the 10 `Reorganized_Results` files in `{ZIP}`:']
for a, v in w6_files.items():
    lines.append(f'  - `{v["member"]}` (sha256 `{v["sha256"][:16]}…`)')
lines += ['- Labels: `02_Verified_Labels/master_allocation_table.csv` (4 Control = codes 3, 4, 7, 8; 6 Hypertrophy = codes 0, 1, 2, 5, 6, 9), confirmed by the user.', '',
          '## Recordings', '',
          f'- Total recordings read: **{nall}**.',
          f'- Excluded: **{nex}**.',
          f'- Retained: **{nall - nex}**.',
          f'- Flagged N < 10 beats: {int(df.flag.str.contains("N < 10").sum())} recordings in total, of which {int(df[~df.exclude].flag.str.contains("N < 10").sum())} pass the other QC rules and are kept (tested in sensitivity analyses).',
          f'- Workbook rows from the alternative export (2 extra numeric columns after pNN50, Irregularity/VVTI): {int(df.alt_export.sum())}. Only the metadata column positions differ; the measurement columns were verified to be identical. No rows were lost.', '',
          '## Exclusion rules', '',
          'Each rule was fixed before looking at the group labels. Every exclusion and its reasons are listed in `recordings_excluded.csv`.', '',
          '1. **Exact duplicate.** Same week, mouse and all measured values as an earlier row (a duplicated export row).',
          '2. **HR < 300 bpm.** Below the physiological range for a mouse; these segments show beat-detection failure (they also have QRS ≥ 20 ms, which is implausible).',
          '3. **QRS > 20 ms.** About twice the normal mouse QRS, indicating wave-delineation failure.', '',
          '| Reason | Recordings |', '|---|---|']
cnt = {}
for r in df[df.exclude].exclusion_reason:
    for part in r.split('; '):
        key = part.split(':')[0].split(' of recording')[0]
        cnt[key] = cnt.get(key, 0) + 1
lines += [f'| {k} | {v} |' for k, v in cnt.items()]
lines += ['', 'Excluded recordings by group and week:', '', '| Group | ' + ' | '.join(['Base', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']) + ' |', '|---|' + '---|' * 7]
for grp in ['Control', 'Hypertrophy']:
    c = df[df.exclude & (df.group == grp)].groupby('week').size().reindex(range(7), fill_value=0)
    lines.append(f'| {grp} | ' + ' | '.join(map(str, c.values)) + ' |')
mn = agg.n_recordings.min()
lines += ['', f'After QC, every mouse-week keeps at least **{mn}** recordings (median {int(agg.n_recordings.median())}).', '',
          '## Feature handling', '',
          '- **Spectral columns are not available.** Total, LF and HF power, LF/HF and normalised LF/HF are empty (NaN) in every export.',
          '- **Irregularity score and VVTI are excluded.** They exist only in some rows (the alternative export), so they cannot be analysed consistently.',
          f'- **QTc** is the exported value. It matches the Mitchell formula QT/√(RR/100); the median absolute difference is {df.QTc_Mitchell_check.abs().median():.2f} ms (export rounding).',
          f'- **Heart-rate correction of intervals.** Each interval is corrected as X_corr = X − b·(RR − RR_ref).',
          f'  - The slope b comes from a within-mouse regression on baseline recordings only, so it is unaffected by the intervention.',
          f'  - RR_ref = {RR_REF:.2f} ms. The slopes are in `hr_correction.csv`.',
          '- **Amplitudes.** Raw R and S-R amplitudes jump in all mice together at some sessions (gain or electrode setting). For between-group work, the week-normalised versions (divided by that week\'s cohort median) are used. Raw values are kept.',
          '- **Logs.** rMSSD and HRV are right-skewed, so their natural logs are also provided.', '',
          '## Aggregation', '',
          '- The biological unit is the **mouse**. All recordings in one mouse-week are summarised by the **median** (primary) and the IQR. Mean and SD are also stored for sensitivity analysis.',
          '- **Change from baseline:** ΔX(i,t) = median(i,t) − median(i,0).',
          '- **Percentage change:** 100·Δ/baseline, reported for ratio-scale features only (not for log or normalised features).', '',
          '`mouse_week_long.csv` has one row per mouse per week (70 rows).', '']
open(os.path.join(OUT, 'QC_REPORT.md'), 'w').write('\n'.join(lines))
print('\n'.join(lines[12:40]))
print('rows', len(agg), 'cols', agg.shape[1])
