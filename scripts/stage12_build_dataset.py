# PLAIN-ENGLISH SUMMARY: Integrated animal dataset workbook (one sheet per data type) and the source manifest with SHA-256 checksums.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 12 / Phase 3 deliverable: MTP_Integrated_Animal_Dataset.xlsx (one workbook, 8 sheets) and
01_Original_Data_References/Source_Manifest_v2.csv (SHA-256 of every source file, old + new).
"""
import os, hashlib, zipfile, json
import numpy as np
import pandas as pd
from stage12_common import *

d = load_endpoint()
al = pd.read_csv(os.path.join(ROOT, '02_Verified_Labels', 'master_allocation_table.csv'))
al.columns = ['animal_id', 'mouse', 'group_folder', 'w6_source_file', 'w6_recordings', 'rows_matched', 'rows_other', 'verification']
mw = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'mouse_week_long.csv'))
rc = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'recordings_clean.csv'))
fd = pd.read_csv(os.path.join(ROOT, '03_Cleaned_Data', 'feature_dictionary.csv')).set_index('feature')
dates = rc.groupby(['mouse', 'week']).date.agg(lambda s: ' / '.join(sorted(s.unique())))
base_date = pd.to_datetime(rc[rc.week == 0].groupby('mouse').date.min())
grp_v2 = {'Control': 'Control (sedentary)', 'Hypertrophy': 'Exercise-trained'}

DICT = []  # (sheet, header, meaning, unit, source, inferred)
SRC_HW = '00_New_Source_Inputs/PCH_HW.BW.TL.xlsx'
SRC_BP = '00_New_Source_Inputs/pch_BP.xlsx'
SRC_MW = '03_Cleaned_Data/mouse_week_long.csv'
SRC_AL = '02_Verified_Labels/master_allocation_table.csv'
SRC_CAN = '11_Experimental_Validation/endpoint_week6_canonical.csv'


def add(sheet, header, meaning, unit, source, inferred='no'):
    DICT.append(dict(sheet=sheet, column=header, meaning=meaning, unit=unit, source_file=source, inferred=inferred))
    return header


# ---------------- Animal_Allocation
S = 'Animal_Allocation'
A = pd.DataFrame({
    add(S, 'Coded mouse no.', 'mouse number in the coded ECG workbook', '-', SRC_AL): al.mouse,
    add(S, 'Animal ID', 'animal identifier (Week-6 ECG folder name without _W6)', '-', SRC_AL): al.animal_id,
    add(S, 'Group (data files)', 'group from ECG folder prefix (C_ = Control); confirmed by investigator (Checkpoint 1)', '-', SRC_AL):
        al.group_folder.replace({'Physiological hypertrophy': 'Hypertrophy'}),
    add(S, 'Group (v2 report name)', 'group name used in the v2 report/deck', '-', 'PROJECT_CONTEXT.md v2'):
        al.group_folder.map(lambda g: 'Control (sedentary)' if g == 'Control' else 'Exercise-trained'),
    add(S, 'ID in HW sheet', 'Animal ID as written in the HW/BW/TL workbook', '-', SRC_HW): al.mouse.map(d.set_index('mouse').source_id_HW),
    add(S, 'ID in BP sheet', 'Animal ID as written in the BP workbook', '-', SRC_BP): al.mouse.map(d.set_index('mouse').source_id_BP),
    add(S, 'W6 ECG source file', 'Week-6 reorganised ECG result file', '-', SRC_AL): al.w6_source_file,
    add(S, 'W6 ECG recordings (n)', 'number of W6 ECG segments in the source file', 'count', SRC_AL): al.w6_recordings,
    add(S, 'Label verification', 'Stage-1 verification status', '-', SRC_AL): al.verification,
}).sort_values('Coded mouse no.')

# ---------------- Week6_HW_BW_TL
S = 'Week6_HW_BW_TL'
H = pd.DataFrame({
    add(S, 'Coded mouse no.', 'coded mouse number', '-', SRC_AL): d.mouse,
    add(S, 'Animal ID', 'animal identifier', '-', SRC_AL): d.animal_id,
    add(S, 'Group', 'v2 group name', '-', SRC_AL): d.group_v2,
    add(S, 'Source ID (HW sheet)', 'ID as written in source', '-', SRC_HW): d.source_id_HW,
    add(S, 'Source row (HW sheet)', 'row number in source sheet', '-', SRC_HW): d.HW_sheet_row,
    add(S, 'BW (g)', 'body weight at endpoint (Week 6); header "BW" has no unit, grams inferred from magnitude; resolution 0.05 g', 'g', SRC_HW, 'yes (unit)'): d.BW_g,
    add(S, 'HW (g)', 'heart weight at endpoint; header "HW" has no unit, grams inferred; recorded to 0.01 g (4 distinct values)', 'g', SRC_HW, 'yes (unit)'): d.HW_g,
    add(S, 'HW (mg)', 'HW x 1000', 'mg', 'derived', 'yes (unit)'): d.HW_mg,
    add(S, 'TL (mm)', 'tibia length; unit stated in header "TL (mm)"', 'mm', SRC_HW): d.TL_mm,
    add(S, 'HW/BW (mg/g)', 'HW (mg) / BW (g)', 'mg/g', 'derived'): d.HW_BW_mg_per_g,
    add(S, 'HW/TL (mg/mm)', 'HW (mg) / TL (mm)', 'mg/mm', 'derived'): d.HW_TL_mg_per_mm,
    add(S, 'BW/TL (g/mm)', 'BW (g) / TL (mm)', 'g/mm', 'derived'): d.BW_TL_g_per_mm,
}).sort_values('Coded mouse no.')

# ---------------- Week6_BP
S = 'Week6_BP'
B = pd.DataFrame({
    add(S, 'Coded mouse no.', 'coded mouse number', '-', SRC_AL): d.mouse,
    add(S, 'Animal ID', 'animal identifier', '-', SRC_AL): d.animal_id,
    add(S, 'Group', 'v2 group name', '-', SRC_AL): d.group_v2,
    add(S, 'Source ID (BP sheet)', 'ID as written in source', '-', SRC_BP): d.source_id_BP,
    add(S, 'Source row (BP sheet)', 'row number in source sheet', '-', SRC_BP): d.BP_sheet_row,
    add(S, 'Systolic BP (mmHg)', 'tail-cuff systolic pressure, per-mouse average of several cycles; unit not written', 'mmHg', SRC_BP, 'yes (unit)'): d.BP_systolic,
    add(S, 'Diastolic BP (mmHg)', 'tail-cuff diastolic pressure (average); unit not written', 'mmHg', SRC_BP, 'yes (unit)'): d.BP_diastolic,
    add(S, 'Mean BP (mmHg)', 'mean arterial pressure (average); ≈ DBP + (SBP−DBP)/3 − 0.28…0.45 mmHg; unit not written', 'mmHg', SRC_BP, 'yes (unit)'): d.BP_mean,
    add(S, 'Cuff rate (bpm)', 'pulse rate from cuff (average); unit not written', 'bpm', SRC_BP, 'yes (unit)'): d.BP_rate,
    add(S, 'Flow (unit not stated)', 'column "Flow"; meaning/unit not defined in source (consistent with VPR tail-cuff tail blood flow)', 'not stated', SRC_BP, 'yes (meaning)'): d.BP_flow,
    add(S, 'Volume (unit not stated)', 'column "Volume"; meaning/unit not defined in source (consistent with VPR tail-cuff tail blood volume)', 'not stated', SRC_BP, 'yes (meaning)'): d.BP_volume,
    add(S, 'Cuff rate flagged', 'True for P_A_3 (240) and P_A_5 (338): implausible cuff rate (robust z < −3.5 vs other cuff rates)', '-', 'stage12_endpoint_stats.py'):
        d.animal_id.isin(['P_A_3', 'P_A_5']),
}).sort_values('Coded mouse no.')

# ---------------- Week6_ECG
S = 'Week6_ECG'
ECGF = ['HR', 'RR', 'HRV', 'log_HRV', 'rMSSD', 'log_rMSSD', 'pNN50', 'CV', 'PR', 'PQ', 'QRS', 'QT', 'QTc', 'ST',
        'QT_dispersion', 'QTc_dispersion', 'PR_RRcorr', 'PQ_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'ST_RRcorr',
        'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
w6 = mw[mw.week == 6].set_index('mouse')


def ecg_header(f, suffix=''):
    u = fd.loc[f, 'unit']
    return f"{fd.loc[f, 'label']}{suffix} ({u})"


cols = {add(S, 'Coded mouse no.', 'coded mouse number', '-', SRC_MW): d.mouse.values,
        add(S, 'Animal ID', 'animal identifier', '-', SRC_MW): d.animal_id.values,
        add(S, 'Group', 'v2 group name', '-', SRC_MW): d.group_v2.values,
        add(S, 'W6 session date(s)', 'recording date(s) of the W6 ECG session', 'date', '03_Cleaned_Data/recordings_clean.csv'):
            [dates.loc[(m, 6)] for m in d.mouse],
        add(S, 'n recordings (W6)', 'number of QC-retained ECG segments summarised', 'count', SRC_MW): d.mouse.map(w6.n_recordings).values}
for f in ECGF:
    h = ecg_header(f, ' — W6 median')
    cols[add(S, h, f'median over W6 segments of: {fd.loc[f, "definition"]}', fd.loc[f, 'unit'], SRC_MW)] = d.mouse.map(w6[f'{f}_median']).values
E6 = pd.DataFrame(cols).sort_values('Coded mouse no.')

# ---------------- Longitudinal_ECG
S = 'Longitudinal_ECG'
MAIN = ['HR', 'RR', 'log_HRV', 'log_rMSSD', 'CV', 'pNN50', 'QTc', 'QT_dispersion', 'QTc_dispersion',
        'PR_RRcorr', 'QRS_RRcorr', 'QT_RRcorr', 'ST_RRcorr', 'R_amplitude_weeknorm', 'SR_amplitude_weeknorm']
lg = mw.sort_values(['mouse', 'week']).copy()
cols = {add(S, 'Coded mouse no.', 'coded mouse number', '-', SRC_MW): lg.mouse.values,
        add(S, 'Animal ID', 'animal identifier', '-', SRC_MW): lg.animal_id.values,
        add(S, 'Group', 'v2 group name', '-', SRC_MW): lg.group.map(grp_v2).values,
        add(S, 'Week (0 = baseline)', 'ECG session (0 = baseline, 1–6 = training weeks)', 'week', SRC_MW): lg.week.values,
        add(S, 'Session date(s)', 'recording date(s) for this mouse-week', 'date', '03_Cleaned_Data/recordings_clean.csv'):
            [dates.loc[(m, w)] for m, w in zip(lg.mouse, lg.week)],
        add(S, 'Day from own baseline', 'days since this mouse\'s first baseline recording date', 'days', '03_Cleaned_Data/recordings_clean.csv'):
            [(pd.to_datetime(dates.loc[(m, w)].split(' / ')[0]) - base_date[m]).days for m, w in zip(lg.mouse, lg.week)],
        add(S, 'n recordings', 'QC-retained segments', 'count', SRC_MW): lg.n_recordings.values}
for f in MAIN:
    cols[add(S, ecg_header(f, ' — median'), f'mouse-week median: {fd.loc[f, "definition"]}', fd.loc[f, 'unit'], SRC_MW)] = lg[f'{f}_median'].values
for f in MAIN:
    cols[add(S, ecg_header(f, ' — Δ from baseline'), 'median(week) − median(baseline) for this mouse', fd.loc[f, 'unit'], SRC_MW)] = lg[f'{f}_delta'].values
LG = pd.DataFrame(cols)

# ---------------- Integrated_Week6_Data
S = 'Integrated_Week6_Data'
w5 = mw[mw.week == 5].set_index('mouse')
cols = {}
for h, v, m_, u, src, inf in [
    ('Coded mouse no.', d.mouse, 'coded mouse number', '-', SRC_AL, 'no'),
    ('Animal ID', d.animal_id, 'animal identifier', '-', SRC_AL, 'no'),
    ('Group', d.group_v2, 'v2 group name', '-', SRC_AL, 'no'),
    ('HW (mg)', d.HW_mg, 'heart weight (0.01 g resolution)', 'mg', SRC_HW, 'yes (unit)'),
    ('BW (g)', d.BW_g, 'body weight at endpoint', 'g', SRC_HW, 'yes (unit)'),
    ('TL (mm)', d.TL_mm, 'tibia length', 'mm', SRC_HW, 'no'),
    ('HW/BW (mg/g)', d.HW_BW_mg_per_g, 'HW/BW', 'mg/g', 'derived', 'no'),
    ('HW/TL (mg/mm)', d.HW_TL_mg_per_mm, 'HW/TL', 'mg/mm', 'derived', 'no'),
    ('BW/TL (g/mm)', d.BW_TL_g_per_mm, 'BW/TL', 'g/mm', 'derived', 'no'),
    ('Systolic BP (mmHg)', d.BP_systolic, 'tail-cuff SBP', 'mmHg', SRC_BP, 'yes (unit)'),
    ('Diastolic BP (mmHg)', d.BP_diastolic, 'tail-cuff DBP', 'mmHg', SRC_BP, 'yes (unit)'),
    ('Mean BP (mmHg)', d.BP_mean, 'tail-cuff mean BP', 'mmHg', SRC_BP, 'yes (unit)'),
    ('Cuff rate (bpm)', d.BP_rate, 'cuff pulse rate', 'bpm', SRC_BP, 'yes (unit)'),
    ('Flow (unit not stated)', d.BP_flow, 'BP-sheet Flow', 'not stated', SRC_BP, 'yes (meaning)'),
    ('Volume (unit not stated)', d.BP_volume, 'BP-sheet Volume', 'not stated', SRC_BP, 'yes (meaning)'),
    ('Cuff rate flagged', d.animal_id.isin(['P_A_3', 'P_A_5']), 'implausible cuff rate flag', '-', 'stage12_endpoint_stats.py', 'no'),
    ('W6 ECG HR (bpm)', d.mouse.map(w6.HR_median), 'W6 median HR', 'bpm', SRC_MW, 'no'),
    ('W6 ECG RR (ms)', d.mouse.map(w6.RR_median), 'W6 median RR', 'ms', SRC_MW, 'no'),
    ('W6 log HRV (ln bpm)', d.mouse.map(w6.log_HRV_median), 'W6 median log HRV', 'ln bpm', SRC_MW, 'no'),
    ('W6 log rMSSD (ln ms)', d.mouse.map(w6.log_rMSSD_median), 'W6 median log rMSSD', 'ln ms', SRC_MW, 'no'),
    ('W6 QRS (ms)', d.mouse.map(w6.QRS_median), 'W6 median QRS', 'ms', SRC_MW, 'no'),
    ('W6 QT RR-corrected (ms)', d.mouse.map(w6.QT_RRcorr_median), 'W6 median RR-corrected QT', 'ms', SRC_MW, 'no'),
    ('W6 QTc Mitchell (ms)', d.mouse.map(w6.QTc_median), 'W6 median QTc', 'ms', SRC_MW, 'no'),
    ('W5 ΔHR (bpm)', d.mouse.map(w5.HR_delta), 'HR change from own baseline at W5', 'bpm', SRC_MW, 'no'),
    ('W6 ΔHR (bpm)', d.mouse.map(w6.HR_delta), 'HR change from own baseline at W6', 'bpm', SRC_MW, 'no'),
    ('W5 Δlog HRV (ln bpm)', d.mouse.map(w5.log_HRV_delta), 'log HRV change from baseline at W5', 'ln bpm', SRC_MW, 'no'),
    ('W6 Δlog HRV (ln bpm)', d.mouse.map(w6.log_HRV_delta), 'log HRV change from baseline at W6', 'ln bpm', SRC_MW, 'no'),
    ('W6 n ECG recordings', d.mouse.map(w6.n_recordings), 'W6 segments', 'count', SRC_MW, 'no'),
]:
    cols[add(S, h, m_, u, src, inf)] = v.values
IW = pd.DataFrame(cols).sort_values('Coded mouse no.')

# ---------------- Missing_Data_Audit
S = 'Missing_Data_Audit'
avail = mw.pivot(index='mouse', columns='week', values='n_recordings')
can = d.set_index('mouse')
rows = []
for r in al.sort_values('mouse').itertuples():
    m = r.mouse
    row = {'Coded mouse no.': m, 'Animal ID': r.animal_id,
           'HW sheet present': bool(m in can.index and pd.notna(can.loc[m, 'HW_g'])),
           'BW present': bool(pd.notna(can.loc[m, 'BW_g'])), 'TL present': bool(pd.notna(can.loc[m, 'TL_mm'])),
           'BP sheet present': bool(pd.notna(can.loc[m, 'BP_systolic'])),
           'All 6 BP columns present': bool(can.loc[m, ['BP_systolic', 'BP_diastolic', 'BP_mean', 'BP_rate', 'BP_flow', 'BP_volume']].notna().all())}
    for w in range(7):
        row[f'ECG {"Base" if w == 0 else "W" + str(w)} (n segments)'] = int(avail.loc[m, w]) if pd.notna(avail.loc[m, w]) else 0
    row['Spelling: ECG folder'] = r.w6_source_file.split('/')[0]
    row['Spelling: HW sheet'] = can.loc[m, 'source_id_HW']
    row['Spelling: BP sheet'] = can.loc[m, 'source_id_BP']
    row['All datasets present'] = all([row['HW sheet present'], row['BW present'], row['TL present'], row['All 6 BP columns present']]
                                      + [row[f'ECG {"Base" if w == 0 else "W" + str(w)} (n segments)'] > 0 for w in range(7)])
    rows.append(row)
MA = pd.DataFrame(rows)
for c in MA.columns:
    add(S, c, {'Coded mouse no.': 'coded mouse number', 'Animal ID': 'animal identifier'}.get(
        c, 'presence check / ID spelling as found in each source' if not c.startswith('ECG') else 'QC-retained ECG segments that week (0 = missing)'),
        'count' if c.startswith('ECG') else '-',
        SRC_MW if c.startswith('ECG') else (SRC_HW if 'HW' in c or c in ('BW present', 'TL present') else (SRC_BP if 'BP' in c else SRC_AL)))
print(MA.to_string())
assert MA['All datasets present'].all()

# ---------------- Data_Dictionary
DD = pd.DataFrame(DICT).rename(columns={'sheet': 'Sheet', 'column': 'Column', 'meaning': 'Meaning', 'unit': 'Unit',
                                         'source_file': 'Source file', 'inferred': 'Inferred?'})
notes = {
    'Animal_Allocation': ['Allocation verified in Stage 1 (02_Verified_Labels/STAGE1_DATA_AUDIT.md). Control n = 4, Exercise-trained n = 6.'],
    'Week6_HW_BW_TL': ['Single post-mortem endpoint (Week 6); not longitudinal. Sheet title in source: "Exp: Physiological Cardiac Hypertrophy Std Males: 03/09/2026"; date ambiguous.'],
    'Week6_BP': ['Source header "Hypertrophy | Week 6". Units, device and measurement date not stated. Values are per-mouse averages of several cuff cycles.'],
    'Week6_ECG': ['Per-mouse Week-6 medians over QC-retained ECG segments (03_Cleaned_Data/mouse_week_long.csv, week == 6). Raw R/SR amplitudes omitted (gain artefact); week-normalised versions given.'],
    'Longitudinal_ECG': ['70 rows = 10 mice × 7 sessions. Δ = median(week) − median(baseline). ECG is longitudinal; endpoint data are NOT.'],
    'Integrated_Week6_Data': ['One row per mouse. Endpoint (HW/BW/TL, BP) + key Week-6 ECG features. Use for per-mouse integration only (n = 10).'],
    'Missing_Data_Audit': [f'All 10 mice present in every dataset: {bool(MA["All datasets present"].all())}. ID spellings differ by file but map 1:1 (string normalisation only).'],
}
write_xlsx(os.path.join(OUT, 'MTP_Integrated_Animal_Dataset.xlsx'), {
    'Animal_Allocation': A, 'Week6_HW_BW_TL': H, 'Week6_BP': B, 'Week6_ECG': E6, 'Longitudinal_ECG': LG,
    'Integrated_Week6_Data': IW, 'Data_Dictionary': DD, 'Missing_Data_Audit': MA}, notes)
IW.to_csv(os.path.join(OUT, 'Integrated_Week6_Data.csv'), index=False)
print('workbook written; dictionary rows', len(DD))

# ---------------- Source manifest v2
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


man = []
old = pd.read_csv(os.path.join(ROOT, '01_Original_Data_References', 'source_files_manifest.csv'))
for r in old.itertuples():
    exists = os.path.exists(r.path) if isinstance(r.path, str) and r.path.startswith('/') else None
    rehash = sha(r.path) if exists else None
    man.append(dict(file=r.path, role=r.role, version='v1 (ECG)', bytes=r.bytes if pd.notna(r.bytes) else (os.path.getsize(r.path) if exists else None),
                    sha256=r.sha256, sha256_rechecked_now=('match' if rehash == r.sha256 else 'MISMATCH') if exists else 'not re-checked (inside zip or path unavailable)',
                    purpose='ECG source (Baseline–W5 coded workbook; W6 reorganised results)',
                    used_by='stage1_audit.py, stage2_preprocess.py -> 03_Cleaned_Data (all ECG analyses, Week6_ECG/Longitudinal_ECG sheets, integration)'))
NEW = [
    ('PCH_HW.BW.TL.xlsx', 'Week-6 gravimetric endpoints (HW, BW, TL)', 'stage12_endpoint_ingest.py -> endpoint_week6_canonical.csv -> stage12_endpoint_stats.py (HW/BW, HW/TL, HW, BW, TL), stage12_integration.py, stage12_build_dataset.py'),
    ('pch_BP.xlsx', 'Week-6 tail-cuff BP (SBP, DBP, MBP, rate, flow, volume)', 'stage12_endpoint_ingest.py -> stage12_endpoint_stats.py (BP family, rate vs ECG), stage12_integration.py, stage12_build_dataset.py'),
    ('Exercise training protocol for Physiological Cardiac Hypertrophy via treadmill.pdf', 'Authoritative treadmill protocol (as planned)', 'stage12_protocol.py -> protocol_weekly_schedule.csv, PROTOCOL.md, S12_protocol_schedule'),
    (next(f for f in os.listdir(SRC) if f.lower().startswith('mtp_present') and f.lower().endswith('.pdf')), 'Mid-semester deck (protocol as described; planned echo/histology; W6 ECG bar charts)', 'PROTOCOL.md three-way comparison; RESULTS_SUMMARY reconciliation notes (read only, text/images)'),
    ('Physiological cardiac hypertrophy males Std.pdf', 'Lab summary figure (fold-change HW/BW, HW/TL, BP; ~36.2% / ~18%)', 'stage12_endpoint_stats.py lab fold-change reproduction'),
    ('week_6_data.zip', 'Archive containing the five files above (as delivered)', 'integrity check only (members hashed below)'),
]
for fn, purpose, used in NEW:
    p = os.path.join(SRC, fn)
    man.append(dict(file=os.path.relpath(p, ROOT), role='v2 new source', version='v2 (endpoint/protocol)', bytes=os.path.getsize(p),
                    sha256=sha(p), sha256_rechecked_now='computed now', purpose=purpose, used_by=used))
with zipfile.ZipFile(os.path.join(SRC, 'week_6_data.zip')) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        h = hashlib.sha256(z.read(info)).hexdigest()
        same = [m['file'] for m in man if m['sha256'] == h and not m['file'].endswith('.zip')]
        man.append(dict(file=f'00_New_Source_Inputs/week_6_data.zip :: {info.filename}', role='zip member', version='v2',
                        bytes=info.file_size, sha256=h, sha256_rechecked_now='computed now',
                        purpose='identical to extracted copy' if same else 'DIFFERS from extracted copy',
                        used_by='; '.join(same) if same else 'not used'))
ing = json.load(open(os.path.join(OUT, 'ingest_audit.json')))
M = pd.DataFrame(man)
M.to_csv(os.path.join(ROOT, '01_Original_Data_References', 'Source_Manifest_v2.csv'), index=False)
print(M[['file', 'bytes', 'sha256_rechecked_now', 'purpose']].to_string())
