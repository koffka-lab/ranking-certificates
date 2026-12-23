"""Reconstruct each alternative, direct hit totals and first valid stops without calling Watch or its solver."""
from pathlib import Path
import numpy as np, json,hashlib,sys,csv,itertools,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from trial import generate
def direct(X,R):
 # Hit lookup counts actual top ranked entries for each possible pair.
 k=X.shape[1];n=k+4
 sp=np.stack([np.where(~np.isin(np.arange(n),row))[0]for row in X])
 desc=[(-1,-1,-1)]
 for v in range(16):
  for a in range(k):desc.extend((v,a,b)for b in [*range(k,n),*range(a+1,k)])
 L=len(desc)
 V=np.repeat(X[None],L,axis=0)
 for i,(v,a,b)in enumerate(desc[1:],1):
  if b>=k:V[i,v,a]=sp[v,b-k]
  else:V[i,v,[a,b]]=V[i,v,[b,a]]
 assert len({v.tobytes()for v in V})==L
 truth=np.stack([R[0]==1,(R[1]==1).swapaxes(-1,-2)],1).transpose(0,3,4,1,2).astype('i1')
 H=np.empty((L,64,2,5),'i1')
 for e in range(64):
  v,w=e//8,e%8+8
  idx=np.where(((V[:,v]!=X[v])|(V[:,w]!=X[w])).any(1))[0]
  H[:,e]=truth[e,X[v],X[w]].sum(0)
  H[idx,e]=truth[e,V[idx,v],V[idx,w]].sum(1)
 def order(y):
  a,b=np.tril_indices(5,-1)
  return np.sign(y[...,a]-y[...,b])
 panel=order(H);pool=order(H.sum((1,2)))
 tests=[]
 for m in (1,2,4):
  for side in [0,8]:
   for a in range(k):
    for u,v in itertools.combinations(range(side,side+8),2):
     if u^v==m:tests.append((u,a,v))
 # Every other side of each tested pair uses its apparent slot.
 incidence=np.stack([(V[:,u,a]!=X[u,a])|(V[:,v,a]!=X[v,a])for u,a,v in tests])
 # Distinct supports are uniquely identified with one adversarial error,
 # by minimum distances within every side-person block.
 graph=np.array([[int(g in (u,v))for u,a,v in tests if a==0 and u<8]for g in range(8)]+[[0]*12])
 assert np.min([np.sum(a!=b)for a,b in itertools.combinations(graph,2)])==3
 return V,tests,desc,sp,incidence,panel,pool
def run(p=D):
 begin=time.time()
 scores=json.loads((p/'Scores.json').read_bytes());cases=iter(csv.DictReader((p/'Cases.csv').open()))
 paths=iter(json.loads((p/'Paths.json').read_bytes()))
 counts=dict(rivals=0,paths=0,verifiedStops=0,matchedRows=0,paidPrefixes=0,paired=0)
 for j,M in enumerate(scores['boards']):
  with np.load(p/('r%03d.npz'%j))as f:Y=f['v'];R=f['r']
  for a,x in [('v',Y),('r',R)]:assert hashlib.sha256(x.tobytes()).hexdigest()==M[a]
  k=M['k'];n=k+4;src=Y.argsort(1)
  assert np.array_equal(np.sort(R,-1),np.broadcast_to(np.arange(1,n+1),R.shape))
  for case,X,C,r in generate(j,R,Y):
   V,tests,desc,sp,E,H,P=direct(X,R);counts['rivals']+=len(V)-1
   token=np.take_along_axis(src,X,1)
   people=np.array([np.bincount(t).argmax()for t in token.T])
   ref=Y[:,people];good=int(np.where((V==ref).all((1,2)))[0].item())
   changed=(H!=H[good]).any((1,2,3));changedPool=(P!=P[good]).any(1)
   eq=E[:,good];first=int(np.argmax(eq))
   assert np.array_equal(eq,[token[u,a]!=token[v,a]for u,a,v in tests])
   for law in ('clean','erase','random','shared'):
    for pol in ('old','fixed','split','focus'):
     b=next(cases);i,x,l,g,steps,got,pad=next(paths)
     assert (i,x,l,g)==(j,case,law,pol)==(int(b['roster']),b['case'],b['law'],b['policy'])
     assert int(b['truth'])==good and int(b['C'])==C and int(b['paid'])==C+24*k+9
     assert int(b['panelWrong'])==changed[got[0]] and int(b['poolWrong'])==changedPool[got[1]]
     counts['matchedRows']+=1;counts['paidPrefixes']+=24*k+10
     if pol=='old':continue
     counts['paths']+=1
     actual=0 if law=='shared'else good
     er={'clean':-1,'erase':first,'random':r,'shared':-1}[law]
     assert len(set(t for t,_ in steps if t>=0))==sum(t>=0 for t,_ in steps)
     # Direct prefix disagreement as an ordinary distance, no remaining-weight recurrence.
     cut=next((q for q,(t,d)in enumerate(steps)if t<0),len(steps))
     ids=np.array([t for t,d in steps[:cut]],int)
     answers=np.array([d for t,d in steps[:cut]],bool)
     assert np.array_equal(answers,E[ids,actual]^(ids==er))
     bad=E[ids]!=answers[:,None]
     if cut<len(steps):
      left=np.where(bad.sum(0)<=1)[0];u,a,b0=desc[left[0]]
      assert all(desc[z][:2]==(u,a) and desc[z][2]>=k for z in left)
      extra=[]
      for t,d in steps[cut:]:
       assert t<0 and -t in left
       assert d==int(-t!=actual)
       extra.append((np.arange(len(V))!=-t)!=bool(d))
      bad=np.vstack([bad,extra])
     assert bad[:,actual].sum()<=1
     for name,B in [('panel',changed if actual==good else (H!=H[0]).any((1,2,3))),('pool',changedPool if actual==good else (P!=P[0]).any(1))]:
      t=int(b[name+'Stop']);assert t<=len(steps)
      if t==0:assert not B.any()
      else:
       d=bad[:t].sum(0,dtype=np.int16)
       assert np.all(d[B]>1) and np.any((d-bad[t-1])[B]<=1)
      counts['verifiedStops']+=1
   counts['paired']+=1
  if j%15==0:print('check',j,round(time.time()-begin,2),flush=True)
 assert next(paths,None)==next(cases,None)==None
 print(counts,flush=True);return counts
if __name__=='__main__':
 s=run()
 if '--record'in sys.argv:(D/'Verification.json').write_text(json.dumps(s,indent=2))
 else:assert s==json.loads((D/'Verification.json').read_bytes())
