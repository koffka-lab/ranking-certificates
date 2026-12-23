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
sys.path.insert(0,str(root/'shield'))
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
 prev.update(e for a in same for e in a);prev.update(bank)
 prev.update(order[7200:9200]);bank=order[9200:14800];candidates=set(bank)
 assert len(candidates)==5600
 assert {ids[x]for x in candidates}.isdisjoint(ids[x]for x in prev)
 assert all(ids[a]==ids[b] and a!=b and ages[a]==ages[b]for a,b in same)
 print('Earlier same-age pairs and prior exams',len(same),len(prev),flush=True)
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
 good=[e for e in good if (np.ptp(data[e].reshape(16,175,12),axis=1)>0).any(1).all()]
 assert len(good)>=4864 and len(prev)==20110
 use=good[:4864]
 assert len(set(ids[e]for e in use))==len(use)
 assert len({keys[e]for e in use})==len(use)and {keys[e]for e in use}.isdisjoint(keys[e]for e in prev)
 assert set(ids[e]for e in use).isdisjoint(ids[e]for e in prev)
 meta=dict(older=len(prev),oldCodes=len(set(ids[e]for e in prev)),codeOverlap=0,traceOverlap=0,reserve=len(bank),valid=len(good),participants=len(use),ages=[min(ages[e]for e in use),max(ages[e]for e in use)],designs=[])
 for name,k,s,base in [('partial',8,22,0),('previous',16,4,3328)]:
  ar=[]
  pool=use[base:base+64*(k+2*s)]
  for i in range(64):
   j=i*(k+2*s);seq=pool[j:j+k+2*s]
   X=np.stack([[data[e][:1400]for e in seq[:k+s]],[data[e][1400:]for e in seq[:k]+seq[k+s:]]])
   assert X.shape==(2,k+s,1400,12)
   ar.append(X)
  x=np.stack(ar);np.save(out/(name+'.npy'),x)
  meta['designs'].append(dict(name=name,k=k,s=s,n=k+s,adults=len(pool),rosters=64,ages=[min(ages[e]for e in pool),max(ages[e]for e in pool)],sha=hashlib.sha256(x.tobytes()).hexdigest()))
 print(meta,flush=True)
 (out/'Eligible.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':screen(_directory('STUDY_SCRATCH'))
