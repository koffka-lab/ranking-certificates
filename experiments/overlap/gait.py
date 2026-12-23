"""GaitRec supplemental eligibility. No window extraction before the age and study-history checks."""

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
import os,hashlib,json,csv,numpy as np,collections
from datetime import datetime
D=Path(__file__).resolve().parent
def screen(out):
 src=_directory('GAIT_SOURCE')
 files={}
 for f in sorted(src.glob('113*.json')):
  m=json.loads(f.read_bytes());z,=m['files'];p=src/z['name']
  assert m['license']['name']=='CC0' and p.stat().st_size==z['size'] and hashlib.md5(p.read_bytes()).hexdigest()==z['computed_md5']
  files[p.name]=p
 assert len(files)==7
 visit=collections.defaultdict(list);age={}
 with files.pop('GRF_metadata.csv').open()as f:
  for r in csv.DictReader(f):
   if r['SPEED']!='2':continue
   i,j=int(r['SUBJECT_ID']),int(r['SESSION_ID'])
   visit[i].append((datetime.strptime(r['SESSION_DATE'],'%d.%m.%Y').date(),j))
   a=r['AGE'].strip();age[i,j]=int(a)if a.isdecimal()else None
 counts=collections.Counter()
 with files[sorted(files)[0]].open()as f:
  for r in csv.DictReader(f):counts[int(r['SUBJECT_ID']),int(r['SESSION_ID'])]+=1
 prior=set();pairs=[];single=[]
 for i,L in sorted(visit.items()):
  def dates(n):return set(t for t,j in L if counts[i,j]>=n)
  if (len(dates(0))==1 and dates(8))or len(dates(4))>=2:prior.add(i);continue
  if not all(age[i,j]!=None and 18<=age[i,j]<=120 for _,j in L):continue
  seq=[(t,j)for t,j in L if counts[i,j]>=3]
  if len(dates(3))>=2:pairs.append((i,min(seq),max(seq)))
  elif len(dates(0))==1 and seq:single.append((i,min(seq)))
 assert len(prior)==2130 and len(pairs)>=48
 rng=np.random.default_rng(99204);sq=iter(rng.permutation(len(single)))
 people=set();rosters=[];days=[];choose=set()
 for part in np.array_split(rng.permutation(len(pairs)),3):
  L=[];R=[]
  for t in part:
   i,(a,x),(b,y)=pairs[t];assert b>a
   L.append((i,x));R.append((i,y));days.append((b-a).days)
  for s in (L,R):
   for j in range(4):
    i,(d,w)=single[next(sq)];s.append((i,w))
   choose.update(s)
  rosters.append([L,R])
 assert len(choose)==2*len(pairs)+24 and len({i for i,j in choose})==len(pairs)+24
 assert not prior.intersection(i for i,j in choose)
 seqs=[]
 for p in sorted(files):
  s=collections.defaultdict(dict)
  with files[p].open()as f:
   rows=csv.reader(f);next(rows)
   for r in rows:
    i,j,v=map(int,r[:3])
    if (i,j)in choose:
     assert v not in s[i,j]
     s[i,j][v]=list(map(float,r[3:]))
  assert s.keys()==choose
  seqs.append(s)
 keys={};dup=set()
 for u in sorted(choose):
  b=sorted(seqs[0][u])[:3]
  assert all(sorted(s[u])[:3]==b for s in seqs)
  w=np.stack([[s[u][t]for s in seqs]for t in b]).transpose(0,2,1)
  assert w.shape==(3,101,6)and np.isfinite(w).all()
  h=hashlib.sha256(w.tobytes()).digest();assert h not in dup;dup.add(h)
  keys[u]=w
 ar=np.stack([[[keys[u] for u in side] for side in r]for r in rosters])
 np.save(out/'gait.npy',ar)
 meta=dict(prior=len(prior),overlap=0,pairs=len(pairs),singlePool=len(single),participants=len(pairs)+24,age=[min(age[z]for z in choose),max(age[z]for z in choose)],days=np.percentile(days,[0,25,50,75,100]).tolist(),sha=hashlib.sha256(ar.tobytes()).hexdigest(),shape=list(ar.shape))
 (out/'Gait.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':screen(_directory('STUDY_SCRATCH'))
