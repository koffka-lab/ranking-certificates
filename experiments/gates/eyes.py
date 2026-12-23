"""Match all potentially used sessions to numeric ages. No public participant IDs."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

from pathlib import Path
import zipfile,json,io,re,hashlib,openpyxl,os
from collections import Counter
root=_directory('EYE_SOURCE')
def check(k):
    p=root/(k+'.zip')
    f=json.loads((root/(k+'.json')).read_bytes())['files'][0]
    with open(p,'rb')as h:assert hashlib.file_digest(h,'md5').hexdigest()==f['computed_md5'] and p.stat().st_size==f['size']
    with zipfile.ZipFile(p)as z:
        book=openpyxl.load_workbook(io.BytesIO(z.read(next(n for n in z.namelist()if n.endswith('xlsx')))),read_only=True,data_only=True)
        it=book.active.values
        fields=list(next(it));age={}
        for r in it:
            pid=int(r[fields.index('Participant ID')]);round_no=int(r[fields.index('Recording round')])if k=='vr'else 1
            a=r[fields.index('Age')]
            assert type(a) in (int,float) and 18<=a<=120 and (round_no,pid) not in age
            age[round_no,pid]=a
        book.close()
        pattern=r'Round_([12])/Subject_[12](\d{3})\.zip$' if k=='gaze' else r'S_([12])(\d{3})_S[12]_(?:5_)?RAN\.csv$'
        valid=set()
        for n in z.namelist():
            g=re.search(pattern,n,re.I)
            if not g:continue
            r,i=map(int,g.groups())
            if k=='gaze':assert n.split('_')[-1][0]==str(r)
            assert age[r if k=='vr'else 1,i]>=18
            valid.add((r,i))
        assert Counter(a for a,i in valid)==({1:322,2:136}if k=='gaze'else {1:407,2:35})
        return valid,dict(source=k,age_rows=len(age),subject_rounds=len(valid),missing_age=0,below18=0,minimum=min(age.values()),age_timing='enrollment' if k=='gaze'else 'same round',checksum_matched=True)
if __name__=='__main__':
    out={k:check(k)[1]for k in ['gaze','vr']}
    print(out);Path('Eyes.json').write_text(json.dumps(out,indent=2))

