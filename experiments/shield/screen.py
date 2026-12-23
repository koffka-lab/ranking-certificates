"""Select disjoint same-recorded-age exam pairs and singletons. No identity fields saved."""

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
sys.path.insert(0,str(D))
import cohorts
def screen(out):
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
 singles=[];same=[];ids={};ages={}
 for p,v in sorted(d.items()):
  for age,x,_,_ in v:
   assert x not in ids
   ids[x]=p;ages[x]=age
  if p in old:continue
  ag=[r[0]for r in v]
  h=sorted(r for r in v if r[2]in(0,1,2,17))
  if len(set(r[3]for r in v))!=1 or min(ag)<18 or max(ag)-min(ag)>6 or not h:continue
  if len(v)==1:
   if h[0][1] not in prev:singles.append(h[0][1])
  elif h[0][0]!=h[-1][0]:
   prev.update([h[0][1],min(x[1]for x in h if x[0]==h[-1][0])])
  elif len(h)>1:same.append((h[0][1],h[1][1]))
 order=np.random.default_rng(934200).permutation(sorted(singles)).tolist()
 prev.update(order[:5200]);bank=order[5200:7200]
 assert len(prev)==3576+2*(1412+768)+5200
 candidates={e for a in same for e in a}|set(bank)
 assert len(candidates)==2*len(same)+2000
 assert {ids[x]for x in candidates}.isdisjoint(ids[x]for x in prev)
 assert all(ids[a]==ids[b] and a!=b and ages[a]==ages[b]for a,b in same)
 print('Pairs and prior exams',len(same),len(prev),flush=True)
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
 good=[];ex=collections.Counter()
 for a,b in same:
  v=bad(a)or bad(b)
  if v:ex[v]+=1
  else:good.append((a,b))
 single=iter(e for e in bank if not bad(e))
 used=set();arrays={};sizes=[];hashes=[]
 for i,r in enumerate(np.array_split(np.random.default_rng(481103).permutation(len(good)),len(good)//16)):
  L,R=zip(*(good[j]for j in r));k=len(r);sizes.append(k)
  a=[list(x)+[next(single)for j in range(4)]for x in (L,R)]
  x=np.stack([[data[y] for y in seq]for seq in a])
  arrays['x%d'%i]=x;hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
  used.update(a[0]+a[1])
 assert len(used)==len(good)*2+8*len(sizes)
 assert len(set(ids[e]for e in used))==len(good)+8*len(sizes)
 assert {keys[e]for e in used}.isdisjoint(keys[e]for e in prev)
 assert min(ages[e]for e in used)>=18
 np.savez(out/'eligible.npz',**arrays)
 meta=dict(priorExams=len(prev),priorCodes=len(set(ids[e]for e in prev)),codeOverlap=0,exactTraceOverlap=0,
           ageRange=[min(ages[e]for e in used),max(ages[e]for e in used)],candidates=len(same),exclusions=dict(ex),
           pairs=len(good),oneSided=8*len(sizes),people=len(used)-len(good),exams=len(used),rosters=len(sizes),sizes=sizes)
 print(meta,flush=True)
 (out/'Cohort.json').write_text(json.dumps(dict(meta,hashes=hashes),indent=2))
if __name__=='__main__':screen(_directory('STUDY_SCRATCH'))
