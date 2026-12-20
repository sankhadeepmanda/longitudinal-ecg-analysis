# PLAIN-ENGLISH SUMMARY: ENDPOINT INGEST. Reads the heart-weight/body-weight/tibia-length and blood-pressure sheets and joins them to the verified animal IDs by string normalisation only.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Phase 1-3 (revision): read the Week-6 endpoint workbooks, normalise animal IDs, join to the verified allocation.

Inputs (read-only): 00_New_Source_Inputs/PCH_HW.BW.TL.xlsx, 00_New_Source_Inputs/pch_BP.xlsx,
                    02_Verified_Labels/master_allocation_table.csv
Output: 11_Experimental_Validation/endpoint_week6_canonical.csv (one row per mouse) + ingest_audit.json

ID normalisation (string-level only, no inference): the three sources write the same animal as
  ECG folder  C_P_A_1 / P_A_1   ->  HW sheet  CP/A/1 / P/A/1   ->  BP sheet  CP_A_1_W6 / P_A_1_W6
We strip the '_W6' suffix, remove '/', '_' and spaces, upper-case, and compare: 'CPA1', 'PA1', ...
"""
import os, re, json
import openpyxl
import pandas as pd

ROOT = os.environ.get('MTP_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root; MTP_ROOT overrides it
SRC = os.path.join(ROOT, '00_New_Source_Inputs')
OUT = os.path.join(ROOT, '11_Experimental_Validation')
os.makedirs(OUT, exist_ok=True)


def norm(s):
    s = str(s).strip().upper()
    s = re.sub(r'_W6$', '', s)
    return re.sub(r'[^A-Z0-9]', '', s)


audit = {'issues': []}

# ---------------- HW / BW / TL
ws = openpyxl.load_workbook(os.path.join(SRC, 'PCH_HW.BW.TL.xlsx'), data_only=True).active
audit['hw_title'] = ws['A1'].value
audit['hw_timepoint'] = ws['A2'].value
hdr = [ws.cell(3, c).value for c in range(1, 5)]
assert hdr == ['Animal ID', 'BW', 'HW', 'TL (mm)'], hdr
hw = []
for r in range(4, ws.max_row + 1):
    v = [ws.cell(r, c).value for c in range(1, 5)]
    if v[0] is None:
        continue
    hw.append({'source_id_HW': v[0], 'BW_g': v[1], 'HW_g': v[2], 'TL_mm': v[3], 'HW_sheet_row': r})
hw = pd.DataFrame(hw)
hw['key'] = hw.source_id_HW.map(norm)

# ---------------- BP
ws = openpyxl.load_workbook(os.path.join(SRC, 'pch_BP.xlsx'), data_only=True).active
audit['bp_A1_B1'] = [ws['A1'].value, ws['B1'].value]
bph = [ws.cell(2, c).value for c in range(2, 8)]
assert bph == ['Systolic', 'Diastolic', 'Mean', 'Rate', 'Flow', 'Volume'], bph
bp = []
for r in range(3, ws.max_row + 1):
    v = [ws.cell(r, c).value for c in range(1, 8)]
    if v[0] is None:
        continue
    bp.append({'source_id_BP': v[0], 'BP_systolic': v[1], 'BP_diastolic': v[2], 'BP_mean': v[3],
               'BP_rate': v[4], 'BP_flow': v[5], 'BP_volume': v[6], 'BP_sheet_row': r})
bp = pd.DataFrame(bp)
bp['key'] = bp.source_id_BP.map(norm)

# ---------------- verified allocation (Stage 1)
al = pd.read_csv(os.path.join(ROOT, '02_Verified_Labels', 'master_allocation_table.csv'))
idcol = [c for c in al.columns if c.lower().startswith('animal')][0]
codecol = [c for c in al.columns if 'coded' in c.lower()][0]
grpcol = [c for c in al.columns if 'group' in c.lower()][0]
al = al.rename(columns={idcol: 'animal_id', codecol: 'mouse', grpcol: 'group_verified'})[['animal_id', 'mouse', 'group_verified']]
al['key'] = al.animal_id.map(norm)

for name, d in [('HW', hw), ('BP', bp), ('ECG', al)]:
    dup = d.key[d.key.duplicated()].tolist()
    if dup:
        audit['issues'].append(f'duplicate IDs in {name}: {dup}')
    audit[f'n_{name}'] = int(len(d))

m = al.merge(hw, on='key', how='outer', indicator='_hw').merge(bp, on='key', how='outer', indicator='_bp')
audit['unmatched_HW'] = m.loc[m._hw != 'both', 'key'].tolist()
audit['unmatched_BP'] = m.loc[m._bp != 'both', 'key'].tolist()
if audit['unmatched_HW'] or audit['unmatched_BP']:
    audit['issues'].append('unmatched IDs present')
m = m.drop(columns=['_hw', '_bp'])

# group implied by each source's own naming (prefix CP = control) must equal verified group
m['group_from_HW_id'] = m.source_id_HW.map(lambda s: 'Control' if norm(s).startswith('CP') else 'Hypertrophy')
m['group_from_BP_id'] = m.source_id_BP.map(lambda s: 'Control' if norm(s).startswith('CP') else 'Hypertrophy')
m['group'] = m.group_verified.map(lambda g: 'Control' if g.startswith('Control') else 'Hypertrophy')
bad = m[(m.group != m.group_from_HW_id) | (m.group != m.group_from_BP_id)]
if len(bad):
    audit['issues'].append(f'group mismatch: {bad.animal_id.tolist()}')

# derived ratios (units: HW and BW in g as recorded; ratios reported in mg/g and mg/mm)
m['HW_mg'] = m.HW_g * 1000
m['HW_BW_mg_per_g'] = m.HW_mg / m.BW_g
m['HW_TL_mg_per_mm'] = m.HW_mg / m.TL_mm
m['BW_TL_g_per_mm'] = m.BW_g / m.TL_mm
cols = ['mouse', 'animal_id', 'group', 'source_id_HW', 'source_id_BP', 'BW_g', 'HW_g', 'HW_mg', 'TL_mm',
        'HW_BW_mg_per_g', 'HW_TL_mg_per_mm', 'BW_TL_g_per_mm', 'BP_systolic', 'BP_diastolic', 'BP_mean',
        'BP_rate', 'BP_flow', 'BP_volume', 'HW_sheet_row', 'BP_sheet_row']
m = m[cols].sort_values(['group', 'mouse']).reset_index(drop=True)
m.to_csv(os.path.join(OUT, 'endpoint_week6_canonical.csv'), index=False)

audit['n_joined'] = int(m.dropna(subset=['HW_g', 'BP_systolic']).shape[0])
audit['HW_resolution_g'] = 0.01
audit['HW_distinct_values_g'] = sorted(m.HW_g.unique().tolist())
audit['unit_notes'] = {
    'BW': 'header "BW", no unit; magnitude 19.6-27.3 -> grams (inferred)',
    'HW': 'header "HW", no unit; magnitude 0.13-0.16 -> grams (inferred), recorded to 0.01 g only',
    'TL': 'header "TL (mm)" (stated)',
    'BP': 'no units in file; Systolic/Diastolic/Mean in range 88-151 consistent with mmHg; Rate 240-538 consistent with bpm; '
          'Flow and Volume undefined in file (consistent with tail-cuff volume-pressure-recording outputs, device not stated)',
}
json.dump(audit, open(os.path.join(OUT, 'ingest_audit.json'), 'w'), indent=2, default=str)
print(m[['mouse', 'animal_id', 'group', 'source_id_HW', 'source_id_BP', 'BW_g', 'HW_g', 'TL_mm', 'HW_BW_mg_per_g',
         'HW_TL_mg_per_mm', 'BP_systolic', 'BP_rate']].round(3).to_string())
print(json.dumps({k: audit[k] for k in ['issues', 'n_HW', 'n_BP', 'n_ECG', 'n_joined', 'unmatched_HW', 'unmatched_BP']}))
