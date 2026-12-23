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

 def good(s,i):
  return sum(len(hashes[hashlib.sha256(x.tobytes()).hexdigest()])==1 for x in data.get((s,i),[]))
 def clean(s,i):
  return good(s,i)==len(data.get((s,i),[])) and good(s,i)>=2
 def match(t,s,i):
  a,b=key('Session-1',i),key(s,i)
  r=E[i]
  return bool(a and b and a[1]==r[7] and isinstance(r[3+t],int)and r[3+t]>0 and b[1]==r[7+t] and a[0]+datetime.timedelta(days=r[3+t])==b[0])
 sw=set()
 for i in sorted(set(E)-used-bad-dup-conflict):
  a,b=key('Session-1',i),key('Session-2',i)
  if a and b and min(a[1],b[1])>=2 and b[0]>a[0]:sw.add(i)
 assert len(sw)==39
 prior=used|sw
 def predicted(i):
  a=key('Session-1',i)
  if not a or a[1]!=E[i][7]:return None
  r=E[i]
  if any(not isinstance(r[j],int) or r[j]<1 for j in [4,5,8,9]):return None
  return tuple((a[0]+datetime.timedelta(days=r[3+t]),r[7+t]) for t in (1,2))
 def seen(i):return (key('Session-2',i),key('Session-3R',i))
 z=[i for i in E if i not in prior|bad|conflict and match(1,'Session-2',i) and clean('Session-1',i) and clean('Session-2',i)]
 assert len(z)==31 and len(prior)==147 and not set(z)&prior
 # Check that all duplicate material in this group is confined to records outside S1 and S2.
 def hx(s,i):return sorted(hashlib.sha256(x.tobytes()).hexdigest()for x in data[s,i])
 assert all(hx('Session-3R',i)==hx('Session-3L',i) and key('Session-3R',i)==key('Session-3L',i) for i in z)
 assert all(len(hashes[h])==1 for i in z for t in ('Session-1','Session-2')for h in hx(t,i))
 # Blind to right-hand codes. The follow-up bundle itself is a release grouping.
 def blind(L,R,makeL,makeR,seed):
  left=collections.defaultdict(list);right=collections.defaultdict(list)
  ids=np.random.default_rng(seed).permutation(sorted(R))
  for pos,i in enumerate(ids):
   if makeR(i) is not None:right[makeR(i)].append(pos)
  for i in L:
   if makeL(i) is not None:left[makeL(i)].append(i)
  proposed=[(v[0],right[n][0])for n,v in left.items() if len(v)==len(right[n])==1]
  return {i:str(ids[t])for i,t in proposed}
 proposed=blind(E,E,predicted,seen,71451)
 assert len(proposed)==16 and sum(i==b for i,b in proposed.items())==15
 disagree={x for i,b in proposed.items()if b!=i for x in (i,b)}
 assert not set(z)&disagree
 confirmed=sorted([i for i in z if proposed.get(i)==i and match(3,'Session-3L',i)])
 assert len(confirmed)==7
 # Secondary reconstruction exhaustively counts compatible tuples, without the lookup code.
 expected=[(i,b)for i in E for b in E if predicted(i) and predicted(i)==seen(b)]
 assert dict((i,b)for i,b in expected if sum(r==i for r,_ in expected)==sum(u==b for _,u in expected)==1)==proposed
 rng=np.random.default_rng(173912)
 ids=list(rng.permutation(confirmed))
 d2=lambda i:key('Session-2',i)
 def f2(i):
  a=key('Session-1',i);return (a[0]+datetime.timedelta(days=E[i][4]),E[i][8])
 freq=collections.Counter(d2(i)for i in ids)
 assert sorted(freq.values())==[1]*5+[2]
 twin=[h for h,i in enumerate(ids)if freq[d2(i)]==2]
 spare=collections.defaultdict(list)
 for i in z:
  if d2(i)not in freq:spare[d2(i)].append(i)
 assert sum(map(len,spare.values()))==10
 # Keep the two distractor date pools disjoint. Favor exact S3 metadata in each pool.
 rank=lambda i:(predicted(i)!=seen(i),i)
 split=next(t for t in sorted(spare)if len(spare[t])==4)
 sp1=sorted(spare[split],key=rank)
 sp2=sorted([i for t,g in spare.items()if t!=split for i in g],key=rank)[:4]
 held=set(ids+sp1+sp2)
 assert len(held)==15 and not prior&held
 assert all(match(1,'Session-2',i)and min(E[i][3],120)>=18 for i in held)
 # Cross-check unmodified source file bytes against a second fresh extraction from the archive.
 import tempfile
 with tempfile.TemporaryDirectory(dir=out.parent)as td:
  subprocess.run([exe,'x','-inul','-o-','-p-',str(f),str(Path(td))+'\\'],check=True)
  for path in sl:
   if path.endswith('.txt'):assert sha(Path(td)/path)==sha(folder/path)
 meta=dict(total=199,previous=len(prior),previouslyUnscored=len(E)-len(prior),eligible=len(z),proposals=len(proposed),correct=sum(i==v for i,v in proposed.items()),ambiguousFollowupDate=2,overlap=0,people=len(held),age=[min(E[i][3]for i in held),max(E[i][3]for i in held)],returnAge=[min(E[i][3]for i in ids),max(E[i][3]for i in ids)],intervals=sorted(E[i][4]for i in ids),boards=[])
 result={}
 for j,tag in enumerate(('registered','interchanged','omitA','omitB')):
  sel=[i for t,i in enumerate(ids)if j<2 or t!=twin[j-2]]
  k=len(sel);left=sel+sp1;right=sel+sp2
  a=blind(left,right,f2,d2,10079+j)
  assert len(a)==(5 if j<2 else 6)and all(u==v for u,v in a.items())
  assert {(x,y)for x in left for y in right if f2(x)==d2(y)}=={(x,y)for x in sel for y in sel if d2(x)==d2(y)}
  if j==1:
   u,v=twin;right[u],right[v]=right[v],right[u]
  X=np.array([[data[s,i][:2]for i in c]for s,c in [('Session-1',left),('Session-2',right)]])
  assert X.shape==(2,k+4,2,3747)
  result[f'x{j}']=X
  meta['boards'].append(dict(k=k,tag=tag,slots=twin if j==1 else [],s2unique=len(a),sha=hashlib.sha256(X.tobytes()).hexdigest()))
 (out/'Eligible.json').write_text(json.dumps(meta,indent=2))
 print(meta)
 return result
if __name__=='__main__':run(home)
