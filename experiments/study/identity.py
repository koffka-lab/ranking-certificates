"""Rebuild reciprocal matches with a different parser and literal table joins.
Uses the source folder only, writes no dates or identifiers. No access to biometric scores.
"""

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

import os,sys,csv,json,subprocess,hashlib,datetime as dt,collections,itertools
from pathlib import Path
import numpy as np
import openpyxl
D=Path(__file__).resolve().parent

def run():
 meta=json.loads((D/'Eligibility.json').read_bytes())
 for n,h in meta['hashes'].items():
  with (_directory('HEARTPRINT_SOURCE')/n).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
 table=openpyxl.load_workbook(_directory('HEARTPRINT_SOURCE')/'metadata.xlsx',read_only=True,data_only=True).worksheets[0]
 records={str(r[0]):r for r in table.iter_rows(min_row=2,values_only=True)if type(r[3])==int and r[3]>=18}
 paths=sorted((_directory('HEARTPRINT_SOURCE')/'extracted'/'Heartprint').rglob('*.txt'))
 assert len(records)==199 and len(paths)==1539
 digest=collections.defaultdict(list);counts=collections.Counter();days=collections.defaultdict(set);found=collections.defaultdict(list)
 for p in paths:
  i=p.parent.name;ss=p.parent.parent.name.split('-')[1]
  assert i in records
  t=p.name[:8];stamp=dt.date(int(t[:4]),int(t[4:6]),int(t[6:]))if t.startswith(('2012','2013','2014','2021','2022'))else dt.date(int(t[4:]),int(t[2:4]),int(t[:2]))
  days[ss,i].add(stamp.toordinal());counts[ss,i]+=1
  with p.open()as f:v=np.fromiter(map(float,itertools.islice(f,3747)),dtype='<f8')
  assert len(v)==3747 and np.isfinite(v).all()
  digest[hashlib.sha256(v.tobytes()).hexdigest()].append(i)
  found[ss,i].append(v)
 assert hashlib.sha256(''.join(sorted(h for h,z in digest.items()for i in z)).encode()).hexdigest()==meta['allFilesDigest']
 exclude={i for z in digest.values()if len(z)>1 for i in z}
 assert len(exclude)==47 and all(len(set(z))==1 for z in digest.values())
 labels={};nblind=0;matches=0
 for t,ss in [(1,'2'),(2,'3R')]:
  edges=[]
  for x,a in records.items():
   if len(days['1',x])!=1 or counts['1',x]!=a[7] or not isinstance(a[3+t],int)or a[3+t]<=0:continue
   for y in records:
    if counts[ss,y]!=a[7+t]or len(days[ss,y])!=1:continue
    if min(days[ss,y])-min(days['1',x])==a[3+t]:edges.append((x,y))
  left=collections.Counter(x for x,y in edges);right=collections.Counter(y for x,y in edges)
  for x,y in edges:
   mutual=left[x]==1 and right[y]==1
   if mutual:
    nblind+=1
    if x!=y:exclude.update((x,y))
    else:matches+=1
   if x==y:labels[ss,x]=mutual
 assert (nblind,matches)==(30,26)
 assigned=set()
 with np.load(_directory('HEARTPRINT_SOURCE')/'eligible.npz') as z:
  for strict,ss in itertools.product([True,False],['2','3R']):
   tag=('unique'if strict else 'linked')+ss
   idx=[i for i in sorted(records) if i not in exclude|assigned and labels.get((ss,i))==strict]
   signals=np.asarray([[found['1',i][:2],found[ss,i][:2]]for i in idx])
   assert np.array_equal(signals,z[tag])
   assert hashlib.sha256(signals.tobytes()).hexdigest()==meta['selectedHashes'][tag]
   assigned.update(idx)
 assert len(assigned)==108
 print('PASS 1539 files, 30 unique proposals, 26 matched, all four arrays and 108 eligible distinct adult codes')
if __name__=='__main__':run()
