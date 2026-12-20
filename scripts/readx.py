# PLAIN-ENGLISH SUMMARY: Reads an .xlsx workbook directly from its XML (no Excel needed); used by the label audit.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
import zipfile, re, sys, xml.etree.ElementTree as ET, json
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def load(p):
    z=zipfile.ZipFile(p)
    ss=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t'%ns['m'])))
    wb=ET.fromstring(z.read('xl/workbook.xml'))
    rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    rmap={r.get('Id'):r.get('Target') for r in rels}
    out={}
    for sh in wb.find('m:sheets',ns):
        t=rmap[sh.get('{%s}id'%ns['r'])]; t=t.lstrip('/'); t=t if t.startswith('xl/') else 'xl/'+t
        rows={}
        for c in ET.fromstring(z.read(t)).iter('{%s}c'%ns['m']):
            ref=c.get('r'); col=re.match(r'[A-Z]+',ref).group(); row=int(ref[len(col):])
            v=c.find('m:v',ns); typ=c.get('t')
            if typ=='s' and v is not None: val=ss[int(v.text)]
            elif typ=='inlineStr': val=''.join(x.text or '' for x in c.iter('{%s}t'%ns['m']))
            elif v is not None:
                try: val=float(v.text)
                except: val=v.text
            else: continue
            ci=0
            for ch in col: ci=ci*26+ord(ch)-64
            rows.setdefault(row,{})[ci]=val
        out[sh.get('name')]=rows
    return out
if __name__=='__main__':
    d=load(sys.argv[1])
    for name,rows in d.items():
        mr=max(rows) if rows else 0; mc=max((max(r) for r in rows.values()),default=0)
        print('=== SHEET',repr(name),'rows',mr,'cols',mc)
        for r in sorted(rows)[:int(sys.argv[2]) if len(sys.argv)>2 else 15]:
            print(r,[rows[r].get(c,'') for c in range(1,min(mc,30)+1)])
