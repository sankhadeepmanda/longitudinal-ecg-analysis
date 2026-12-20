# PLAIN-ENGLISH SUMMARY: LABEL AUDIT. Matches every row of each Week-6 animal file to the coded workbook on 17 values, which proves which coded mouse (0-9) is which animal (C_P_A_k = control, P_A_k = exercised). Output: stage1_audit.json.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 1 — Week 6 reorganised-result audit and label verification.

Reads (never modifies):
  * the extracted Week-6 zip (one folder per animal, Reorganized_Results/<ID>_W6.xls = tab-separated text)
  * the coded longitudinal workbook (sheets Baseline..Week 6, ID = week*10 + mouse code 0-9)
Matches every Week-6 reorganised row to the coded Week-6 sheet by exact parameter values, to map
animal folder names (C_P_A_k / P_A_k) onto coded mouse numbers 0-9.
"""
import sys, os, re, json, hashlib, glob, collections
sys.path.insert(0, sys.argv[3])
from readx import load

W6DIR, XLSX, _, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(OUT, exist_ok=True)
NUM = ['N', 'HR', 'HRV', 'CV', 'RR', 'PQ', 'PR', 'QRS', 'QT', 'ST', 'QTC', 'QT_dispersion', 'QTc_dispersion',
       'mean_SR_amplitude', 'mean_R_amplitude', 'rMSSD', 'pNN50 (>6ms)']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def fnum(v):
    try:
        return round(float(v), 3)
    except (TypeError, ValueError):
        return None


def read_tab(p):
    lines = open(p, encoding='latin-1').read().replace('\r\n', '\n').split('\n')
    hdr = lines[0].split('\t')
    rows = []
    for ln in lines[2:]:
        if not ln.strip():
            continue
        f = ln.split('\t')
        rows.append(dict(zip(hdr, f)))
    return hdr, rows


def key(d):
    return tuple(fnum(d.get(k)) for k in NUM)


# ---------------- Week-6 folders
audit = {'folders': [], 'issues': []}
folders = sorted(d for d in os.listdir(W6DIR) if os.path.isdir(os.path.join(W6DIR, d)))
W6 = {}
for fd in folders:
    m = re.fullmatch(r'(C_P_A|P_A)_(\d+)_W6', fd)
    reorg = sorted(glob.glob(os.path.join(W6DIR, fd, 'Reorganized_Results', '*')))
    res_txt = sorted(glob.glob(os.path.join(W6DIR, fd, 'result', '*_result.txt')))
    other = [p for p in glob.glob(os.path.join(W6DIR, fd, '*')) if os.path.isfile(p)]
    info = {'folder': fd, 'prefix': m.group(1) if m else None, 'animal_no': int(m.group(2)) if m else None,
            'reorganised_files': [os.path.relpath(p, W6DIR) for p in reorg], 'n_result_txt': len(res_txt),
            'n_other_top_level_files': len(other)}
    if len(reorg) != 1:
        audit['issues'].append(f'{fd}: {len(reorg)} reorganised files (expected exactly 1)')
    if reorg:
        p = reorg[0]
        hdr, rows = read_tab(p)
        info['sha256'] = sha(p); info['n_rows'] = len(rows)
        info['data_files'] = [r['Data_File_Name'] for r in rows]
        stamps = [re.search(r'(\d\d/\d\d/\d{4}) at time (\d\d:\d\d)', r.get('Time Stamp', '') or '') for r in rows]
        info['dates'] = sorted({s.group(1) for s in stamps if s})
        info['time_range'] = [min(s.group(2) for s in stamps if s), max(s.group(2) for s in stamps if s)] if any(stamps) else None
        # header fields that might carry an explicit label
        info['animal_id_field'] = sorted({(r.get('ANIMAL ID#') or '').strip() for r in rows})
        info['comments_field'] = sorted({(r.get('Comments') or '').strip() for r in rows})
        dup_names = [k for k, v in collections.Counter(info['data_files']).items() if v > 1]
        dup_vals = [k for k, v in collections.Counter(key(r) for r in rows).items() if v > 1]
        if dup_names:
            audit['issues'].append(f'{fd}: duplicate Data_File_Name rows {dup_names}')
        if dup_vals:
            audit['issues'].append(f'{fd}: {len(dup_vals)} rows with identical parameter values')
        bad_prefix = [n for n in info['data_files'] if not n.startswith(fd)]
        if bad_prefix:
            audit['issues'].append(f'{fd}: rows whose Data_File_Name does not belong to this folder: {bad_prefix}')
        # consistency with per-segment result/*.txt files
        rt = {}
        for q in res_txt:
            h2, r2 = read_tab(q)
            for r in r2:
                rt[r['Data_File_Name'].strip()] = key(r)
        mism = [r['Data_File_Name'] for r in rows if r['Data_File_Name'].strip() in rt and rt[r['Data_File_Name'].strip()] != key(r)]
        missing_in_txt = [r['Data_File_Name'] for r in rows if r['Data_File_Name'].strip() not in rt]
        info['rows_matching_result_txt'] = len(rows) - len(mism) - len(missing_in_txt)
        info['rows_mismatch_result_txt'] = mism
        info['rows_without_result_txt'] = missing_in_txt
        info['result_txt_not_in_reorganised'] = sorted(set(rt) - {r['Data_File_Name'].strip() for r in rows})
        W6[fd] = rows
    audit['folders'].append(info)

# ---------------- coded workbook
WB = load(XLSX)
coded = {}
for wi, sh in enumerate(['Baseline', 'Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5', 'Week 6']):
    rows = WB[sh]; hdr = rows[1]
    col = {v: k for k, v in hdr.items() if isinstance(v, str)}
    for r in sorted(rows):
        if r <= 2:
            continue
        c = rows[r]; code = c.get(1)  # column A = coded ID in every sheet
        if not isinstance(code, float):
            continue
        d = {k: c.get(col[k]) for k in NUM if k in col}
        # alternative export (shifted) rows: detect by Warning column being numeric
        d['_code'] = int(code); d['_week'] = wi; d['_row'] = r
        d['_ts'] = next((v for v in c.values() if isinstance(v, str) and 'Recorded' in v), None)
        coded.setdefault(wi, []).append(d)

avail = collections.defaultdict(lambda: [0] * 7)
for wi, rows in coded.items():
    for d in rows:
        w, m = divmod(d['_code'], 10)
        if w != wi:
            audit['issues'].append(f'coded sheet week {wi} row {d["_row"]}: code {d["_code"]} implies week {w}')
        avail[m][wi] += 1

# ---------------- match Week-6 folders to coded Week-6 mice
c6 = collections.defaultdict(list)
for d in coded[6]:
    c6[d['_code'] % 10].append(key(d))
match = {}
for fd, rows in W6.items():
    ks = [key(r) for r in rows]
    scores = {}
    for m, ck in c6.items():
        cnt = collections.Counter(ck)
        hit = 0
        for k in ks:
            if cnt[k] > 0:
                hit += 1; cnt[k] -= 1
        scores[m] = hit
    best = max(scores, key=scores.get)
    second = sorted(scores.values())[-2]
    match[fd] = {'mouse_code': best, 'rows_matched': scores[best], 'rows_in_reorganised': len(ks),
                 'rows_in_coded_W6': len(c6[best]), 'second_best_hits': second}
# bijection check
codes = [v['mouse_code'] for v in match.values()]
if len(set(codes)) != len(codes):
    audit['issues'].append(f'Week-6 folder -> coded mouse mapping is not one-to-one: {codes}')

audit['match'] = match
audit['availability'] = {m: avail[m] for m in sorted(avail)}
audit['coded_W6_counts'] = {m: len(v) for m, v in sorted(c6.items())}
json.dump(audit, open(os.path.join(OUT, 'stage1_audit.json'), 'w'), indent=1, default=str)

print('ISSUES:', audit['issues'] or 'none')
for f in audit['folders']:
    print(f['folder'], 'reorg', f['reorganised_files'], 'rows', f.get('n_rows'), 'result.txt', f['n_result_txt'],
          'match txt', f.get('rows_matching_result_txt'), 'mism', len(f.get('rows_mismatch_result_txt', [])),
          'no txt', len(f.get('rows_without_result_txt', [])), 'txt-not-in-reorg', len(f.get('result_txt_not_in_reorganised', [])),
          'dates', f.get('dates'), f.get('time_range'), 'ID field', f.get('animal_id_field'), 'comments', f.get('comments_field'))
print()
for fd, v in sorted(match.items(), key=lambda kv: kv[1]['mouse_code']):
    print(fd, '->', v)
print('availability (recordings per week B..W6):')
for m in sorted(avail):
    print(m, avail[m])
