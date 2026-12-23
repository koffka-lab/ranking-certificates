"""Local-only source gate, REDACTED output. No scores and no keys outside private input area."""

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

import json,hashlib,re,datetime,collections,subprocess,os
from pathlib import Path
import openpyxl,numpy as np
home=Path(__file__).resolve().parent

def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def date(n):
 f=n.split('_')
 return datetime.datetime.strptime(f[0],'%Y%m%d' if len(f[2])==2 else '%d%m%Y').date()
def run(out):
 d=json.loads((_directory('HEARTPRINT_SOURCE')/'article.json').read_bytes())
 assert d['doi']=='10.6084/m9.figshare.20105354.v3'
 files={'metadata.xlsx':('36011558','b911827ea5991bbe40e550f2b90b5b9d'),'heartprint.rar':('36275853','4fe45991752d107b9bc4d180c12d2131')}
 for f,(idx,h)in files.items():
  meta,=[x for x in d['files']if str(x['id'])==idx]
  with open(_directory('HEARTPRINT_SOURCE')/f,'rb')as a:assert meta['supplied_md5']==meta['computed_md5']==h==hashlib.file_digest(a,'md5').hexdigest()
  assert (_directory('HEARTPRINT_SOURCE')/f).stat().st_size==meta['size']
 shts=[list(z.values)for z in openpyxl.load_workbook(_directory('HEARTPRINT_SOURCE')/'metadata.xlsx',read_only=True,data_only=True)]
 a=shts[0][1:];assert all(x[:11]==y[:11]for x,y in zip(*shts,strict=True))
 assert len(a)==len(set(r[0]for r in a))==220 and shts[0][0][3]=='Age_at (S1)'
 E={r[0]:r for r in a if isinstance(r[3],int)and r[3]>=18}
 exe=os.environ.get('UNRAR') or 'unrar'
 f=_directory('HEARTPRINT_SOURCE')/'heartprint.rar';sl=subprocess.check_output([exe,'lb','-p-',str(f)]).decode('ascii').splitlines()
 assert len(sl)==len(set(sl))
 R=collections.defaultdict(list)
 for p in sl:
  assert re.fullmatch(r'Heartprint(\\Session-(1|2|3R|3L)(\\\d{3}(\\\d{8}_\d{4}_\d{2,3}_ECG\.txt)?)?)?',p)
  if p.endswith('.txt'):
   _,s,i,n=p.split('\\');assert i in E
   R[s,i].append(n)
 assert sum(map(len,R.values()))==1539 and set(i for _,i in R)==set(E)
 folder=_directory('HEARTPRINT_SOURCE')/'extracted'
 assert folder.exists()
 assert len(list(folder.rglob('*.txt')))==1539
 report={'hashes':{p:sha(_directory('HEARTPRINT_SOURCE')/p) for p in files},'registered':len(E),'unusableRows':len(a)-len(E),'files':1539,'age':[min(x[3]for x in E.values()),max(x[3]for x in E.values())]}
 data={};hashes=collections.defaultdict(list);bad=set();lens=collections.Counter()
 for (s,i),names in R.items():
  X=[]
  for n in sorted(names):
   p=folder/'Heartprint'/s/i/n
   assert p.resolve().is_relative_to(folder.resolve())
   x=np.loadtxt(p,max_rows=3747)
   lens[len(x)]+=1
   if len(x)!=3747 or not np.isfinite(x).all()or np.std(x)==0:bad.add(i)
   hashes[hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()].append(i)
   X.append(x)
  data[s,i]=X
 dup={i for z in hashes.values()if len(z)>1 for i in z}
 report.update(flatOrMalformed=len(bad),duplicateCodes=len(dup),lengths={str(k):v for k,v in lens.items()})
 def key(s,i):
  z=R.get((s,i),[])
  days=set(map(date,z))
  return (days.pop(),len(z))if len(days)==1 else None
 # No right code in comparison. Test a reciprocal unique prediction
 # over ALL candidate groups before revealing the right code.
 st=[];ext=[];conflict=set()
 for t,s in [(1,'Session-2'),(2,'Session-3R')]:
  right=collections.defaultdict(list);left=collections.defaultdict(list)
  rng=np.random.default_rng(3201+t)
  blinded=list(rng.permutation(sorted(i for z,i in R if z==s)))
  for j,i in enumerate(blinded):
   target=key(s,i)
   if target is not None:right[target].append(j)
  for i,r in E.items():
   start=key('Session-1',i)
   if not(start and start[1]==r[7]and isinstance(r[3+t],int)and r[3+t]>0 and isinstance(r[7+t],int)):continue
   left[start[0]+datetime.timedelta(days=r[3+t]),r[7+t]].append(i)
  pred=[(ll[0],right[g][0])for g,ll in left.items() if len(ll)==len(right[g])==1]
  ok=[i for i,j in pred if i==blinded[j]]
  for i,j in pred:
   if i!=blinded[j]:conflict.update((i,blinded[j]))
  exact=[i for g,ll in left.items()for i in ll if i in [blinded[j]for j in right[g]]]
  report[s]=dict(groups=len(blinded),exact=len(exact),predicted=len(pred),confirmed=len(ok),disagree=len(pred)-len(ok))
  for i in exact:
   if i in bad|dup:continue
   v=(i,s,E[i][3+t])
   if i in ok:st.append(v)
   else:ext.append(v)
 used=set();groups={}
 for prefix,source in [('unique',st),('linked',ext)]:
  for s in ['Session-2','Session-3R']:
   name=prefix+s[8:]
   z=sorted(v for v in source if v[1]==s and v[0] not in used|conflict)
   groups[name]=z
   used.update(i for i,_,_ in z)
 report['groups']={g:len(z)for g,z in groups.items()}
 report['included']=len(used)
 report['conflictCodes']=len(conflict)
 report['conflictsAmongDuplicates']=len(conflict&dup)
 report['betweenCodeDuplicates']=len({i for z in hashes.values()if len(set(z))>1 for i in z})
 report['allFilesDigest']=hashlib.sha256(''.join(sorted(h for h,z in hashes.items() for i in z)).encode()).hexdigest()
 report['ageIncluded']=[min(E[i][3]for i in used),max(E[i][3]for i in used)]
 report['intervals']={g:[int(min(a[-1]for a in z)),float(np.median([a[-1]for a in z])),int(max(a[-1]for a in z))]for g,z in groups.items()if z}
 signals={}
 for g,z in groups.items():
  signals[g]=np.array([[data['Session-1',i][:2],data[s,i][:2]]for i,s,t in z])
  assert signals[g].shape==(len(z),2,2,3747)
 report['selectedHashes']={g:hashlib.sha256(x.tobytes()).hexdigest()for g,x in signals.items()}
 prior=json.loads((home.parent/'study/Eligibility.json').read_bytes())
 assert report==prior and len(used)==108
 # Use only previously unscored codes, never the six conflicted or repeated records.
 eligible=[];delta=[];match=[];freq=collections.Counter()
 for i in sorted(set(E)-used-bad-dup-conflict):
  first=key('Session-1',i);second=key('Session-2',i)
  if not(first and second and min(first[1],second[1])>=2 and second[0]>first[0]):continue
  eligible.append(i);gap=(second[0]-first[0]).days
  delta.append(gap);row=E[i]
  match.append(abs(gap-row[4])==1 and first[1]==row[7] and second[1]==row[8])
  freq['intervalEqual']+=int(gap==row[4])
  freq['countsEqual']+=int(first[1]==row[7] and second[1]==row[8])
 assert len(eligible)==39 and used.isdisjoint(eligible)
 meta=dict(previous=108,adult=len(eligible),overlap=0,age=[min(E[i][3]for i in eligible),max(E[i][3]for i in eligible)],allIntervals=np.percentile(delta,[0,25,50,75,100]).tolist(),checks=dict(freq),boards=[])
 signals={};usednew=set();days=[]
 rng=np.random.default_rng(172156)
 for j,batch in enumerate([rng.permutation(np.flatnonzero(match)),rng.permutation(np.flatnonzero(~np.asarray(match)))]):
  codes=[eligible[x]for x in batch];k=len(batch)-8
  assert not usednew.intersection(codes);usednew.update(codes)
  days.extend(delta[x]for x in batch[:k])
  left=codes[:k+4];right=codes[:k]+codes[k+4:]
  X=np.array([[data[s,i][:2]for i in c]for s,c in [('Session-1',left),('Session-2',right)]])
  assert X.shape==(2,k+4,2,3747)
  assert set(left)&set(right)==set(codes[:k])
  assert all(len(hashes[hashlib.sha256(x.tobytes()).hexdigest()])==1 for x in X.reshape(-1,3747))
  signals[f'x{j}']=X
  meta['boards'].append(dict(k=k,dates=np.percentile([delta[x]for x in batch[:k]],[0,50,100]).tolist(),discrepancies=sorted([abs(delta[x]-E[eligible[x]][4])for x in batch]),sha=hashlib.sha256(X.tobytes()).hexdigest()))
 meta['returns']=np.percentile(days,[0,25,50,75,100]).tolist()
 assert len(usednew)==39 and len(days)==23
 (out/'Eligible.json').write_text(json.dumps(meta,indent=2))
 print(meta)
 return signals
if __name__=='__main__':run(home)
