"""Select previously unused ECG exams and gaze rounds. No personal codes are written."""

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

import os,sys,hashlib,json,csv,collections
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
root=D.parent
sys.path.insert(0,str(root/'shield'))
import cohorts
def ecg(out):
 parts,groups,old1=cohorts.ecg_indices()
 old={p for g in groups.values() for p,*_ in g}
 prev=set(old1)|{z for g in groups.values()for p,a,b,gap in g for z in (a,b)}
 parts.append({})
 d=collections.defaultdict(list)
 with cohorts.check('exams.csv').open()as f:
  for a in csv.DictReader(f):
   i=int(a['trace_file'].split('part')[1].split('.')[0]);e=int(a['exam_id'])
   if i==17:parts[-1][e]=1
   d[a['patient_id']].append((int(a['age']),e,i,a['is_male']))
 assert len(d)==233770 and len(old)==1660 and len(prev)==3576
 new=[];singles=[];same=[];ids={};ages={}
 for p,v in sorted(d.items()):
  for age,x,_,_ in v:
   assert x not in ids
   ids[x]=p;ages[x]=age
  if p in old:continue
  ag=[r[0]for r in v]
  h=sorted(r for r in v if r[2]in(0,1,2,17))
  if len(h)>1 and min(ag)>=18 and max(ag)-min(ag)==7 and len({r[3]for r in v})==1 and h[-1][0]>h[0][0]:
   new.append((h[0][1],min(t[1]for t in h if t[0]==h[-1][0])))
  if len(set(r[3]for r in v))!=1 or min(ag)<18 or max(ag)-min(ag)>6 or not h:continue
  if len(v)==1:
   if h[0][1] not in prev:singles.append(h[0][1])
  elif h[0][0]!=h[-1][0]:
   prev.update([h[0][1],min(x[1]for x in h if x[0]==h[-1][0])])
  elif len(h)>1:same.append((h[0][1],h[1][1]))
 order=np.random.default_rng(934200).permutation(sorted(singles)).tolist()
 prev.update(order[:5200]);bank=order[5200:7200]
 assert len(prev)==3576+2*(1412+768)+5200
 prev.update(e for a in same for e in a);prev.update(bank)
 prev.update(order[7200:14800]);bank=order[14800:15300]
 candidates=set(bank)|{e for pair in new for e in pair}
 assert len(prev)==25710 and len(new)==127 and len(candidates)==754
 assert {ids[x]for x in candidates}.isdisjoint(ids[x]for x in prev)
 assert all(ids[a]==ids[b] and a!=b and ages[a]==ages[b]for a,b in same)
 print('Earlier same-age pairs and prior exams',len(same),len(prev),flush=True)
 prev.update(candidates)
 assert len(prev)==26464
 previous={ids[z]for z in prev}
 new=[]
 for p,v in sorted(d.items()):
  ag=[x[0]for x in v]
  if min(ag)<18 or max(ag)-min(ag)>6 or len({r[3]for r in v})!=1:continue
  h=sorted((a,e)for a,e,i,sex in v if i in (0,1,2,17)and e not in prev)
  if len(h)>=2 and h[-1][0]>h[0][0]:
   new.append((h[0][1],min(e for a,e in h if a==h[-1][0])))
 bank=order[15300:15600]
 candidates={x for g in new for x in g}|set(bank)
 assert len(new)==70 and len(candidates)==440 and not candidates.intersection(prev)
 assert all(ids[a]in previous and ids[a]==ids[b]for a,b in new)
 assert not previous.intersection(ids[x] for x in bank)
 keys={};data={}
 for i,part in zip((0,1,2,17),parts):
  got=cohorts.read_shard(i,part,candidates|prev)
  for idx,x in got.items():
   assert idx not in keys
   keys[idx]=hashlib.sha256(x.tobytes()).digest()
   if idx in candidates:data[idx]=x
  print('verified',i,len(got),flush=True)
  del got
 assert set(keys)==candidates|prev
 freq=collections.Counter(keys.values())
 def bad(e):
  if freq[keys[e]]!=1:return 'duplicate'
  x=data[e]
  if not np.isfinite(x).all():return 'nonfinite'
  if not (np.ptp(x.reshape(8,350,12),axis=1)>0).any(1).all():return 'flat'
  return ''
 good=[e for e in bank if not bad(e)]
 records=[];features={}
 for q,(lo,hi) in enumerate([(1,6)]):
  pairs=[(x,y)for x,y in new if lo<=ages[y]-ages[x]<=hi and not bad(x)and not bad(y)]
  rng=np.random.default_rng(961300+q)
  chosen=np.array(pairs)[rng.permutation(len(pairs))]
  m=max(1,len(chosen)//8);size=len(records)
  for batch in np.array_split(chosen,m):
   a,b=batch.T;k=len(a)
   lx=list(a)+good[:4];rx=list(b)+good[4:8];del good[:8]
   used=lx+rx
   assert len(set(ids[x]for x in used))==k+8 and len(set(keys[x] for x in used))==2*k+8
   X=np.asarray([[data[x]for x in side]for side in (lx,rx)])
   assert X.shape==(2,k+4,2800,12)
   records.append(dict(kind='ECG',k=k,ages=[min(ages[x]for x in used),max(ages[x]for x in used)],gap=sorted([ages[y]-ages[x]for x,y in batch]),sha=hashlib.sha256(X.tobytes()).hexdigest()))
   features['x%d'%(len(records)-1)]=X
  print('age difference',lo,hi,len(chosen),'rosters',len(records)-size)
 np.savez_compressed(out/'eligible.npz',**features)
 meta=dict(priorExams=len(prev),priorCodes=len({ids[x]for x in prev}),candidates=len(new),usable=sum(r['k']for r in records),sparePool=len(bank),recurrentCodes=sum(r["k"] for r in records),sharedExams=0,duplicatesWithIndex=0,boards=records)
 (out/'ECG.json').write_text(json.dumps(meta,indent=2));print({k:v for k,v in meta.items() if k!='boards'},flush=True)
import zipfile,io,re,openpyxl
def gaze(out):
 src=_directory('EYE_SOURCE')
 a=json.loads((src/'gaze.json').read_bytes())['files'][0];p=src/'gaze.zip'
 with p.open('rb')as h:assert p.stat().st_size==a['size']and hashlib.file_digest(h,'md5').hexdigest()==a['computed_md5']
 raw=set();seq={};miss=[];good=collections.Counter()
 with zipfile.ZipFile(p)as z:
  book=openpyxl.load_workbook(io.BytesIO(z.read(next(n for n in z.namelist()if n.endswith('xlsx')))),read_only=True,data_only=True)
  it=book.active.values;fields=list(next(it));ages={int(r[fields.index('Participant ID')]):r[fields.index('Age')]for r in it}
  book.close()
  assert len(ages)==322
  for path in sorted(z.namelist()):
   m=re.fullmatch(r'Round_([5678])/Subject_[5678](\d{3})\.zip',path)
   if not m:continue
   r,i=map(int,m.groups())
   if not (isinstance(ages.get(i),(float,int)) and 18<=ages[i]<=120):continue
   with zipfile.ZipFile(io.BytesIO(z.read(path)))as inner:
    for name in inner.namelist():
     match=re.search(r'S_([5678])(\d{3})_S([12])_RAN\.csv$',name,re.I)
     if not match:continue
     u,j,v=map(int,match.groups());assert (u,j)==(r,i) and (i,r,v)not in seq
     blob=inner.read(name);h=hashlib.sha256(blob).digest();assert h not in raw;raw.add(h)
     X=np.loadtxt(io.BytesIO(blob),delimiter=',',skiprows=1,usecols=(0,1,2,3))
     if not np.isfinite(X[:,0]).all()or(np.diff(X[:,0])<0).any():continue
     ok=True;wseq=[]
     for w in np.array_split(X,4):
      valid=np.isfinite(w[:,1:3]).all(1)&(w[:,3]==0)
      t=w[:,0];grid=np.arange(t[0],t[-1],4.)
      if valid.sum()<2 or len(grid)<257:ok=False;break
      Y=np.stack([np.interp(grid,t[valid],a[valid])for a in w[:,1:3].T])
      if not np.ptp(Y,axis=1).any():ok=False;break
      wseq.append(Y);miss.append(1-valid.mean())
     if ok:seq[i,r,v]=wseq;good[r,v]+=1
 print(len(raw),len(seq),good,flush=True)
 def valid_ids(r):
  return {i for i in ages if all((i,t,v)in seq for t in (r,r+1)for v in (1,2))}
 subjects=valid_ids(5)|valid_ids(7)
 records=[];arrays={}
 used=set()
 for r,bucket in [(5,valid_ids(5)-valid_ids(7)),(7,valid_ids(7))]:
  assert len(bucket)>=26 and used.isdisjoint(bucket)
  used.update(bucket)
  perm=np.random.default_rng(961300+r).permutation(sorted(bucket))
  for batch in np.array_split(perm,2):
   l=len(records);k=len(batch)-8
   for u,(rnd,side)in enumerate([(r,batch[:k+4]),(r+1,np.r_[batch[:k],batch[k+4:]])]):
    for j,i in enumerate(side):
     for v in range(8):arrays[f'{l}_{u}_{j}_{v}']=seq[i,rnd,1+v//4][v%4]
   records.append(dict(kind=f'Gaze{r}{r+1}',k=k,ages=[min(ages[i] for i in batch),max(ages[i]for i in batch)]))
 assert used==subjects
 np.savez_compressed(out/'eye.npz',**arrays)
 meta=dict(boards=records,uniqueFiles=len(raw),valid=len(seq),participants=len(used),sha=hashlib.sha256(b''.join(a.tobytes() for a in arrays.values())).hexdigest())
 (out/'Eye.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':
 out=_directory('STUDY_SCRATCH')
 if 'eye' in sys.argv:gaze(out)
 else:ecg(out)
