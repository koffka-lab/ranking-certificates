"""Blind simulation and contemporaneous answer budgeting. The oracle can access the reference."""
from pathlib import Path
import sys,hashlib,json,collections,itertools,csv,time
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from model import *
from engine import Paid
def generate(i,R,V):
 k=len(V[0])-4;n=k+4;rng=np.random.default_rng(717000+i)
 p=R[0].sum(1)+R[1].sum(1).transpose(0,2,1)
 P=np.argsort(p.reshape(64,-1),kind='stable')
 for label in ['clean','move','rank','swap']:
  B=V[:,:k].copy()
  if label!='clean':
   v=int(rng.integers(16));a=int(rng.integers(k))
   if label=='swap':
    b=int(rng.choice([j for j in range(k) if j!=a]))
    B[v,a],B[v,b]=B[v,b],B[v,a]
   else:
    spare=sorted(V[v,k:].tolist())
    def value(x):
     if v<8:return sum(int(p[8*v+w,x,B[8+w,a]])for w in range(8))
     return sum(int(p[8*w+v-8,B[w,a],x])for w in range(8))
    B[v,a]=rng.choice(spare)if label=='move'else min(spare,key=value)
  truth=board(B,n)
  Y=truth.copy()
  for j,e in enumerate(rng.permutation(64)[:7]):
   a,b=rng.choice(np.argwhere(truth[e]==(j%2==0)));Y[e,a,b]=not Y[e,a,b]
  assert (Y!=truth).sum()==7
  A=Paid(Y);U=apparent(A,P)
  assert np.array_equal(board(U,n),truth)
  C=int((A.X>=0).sum());M=24*k+9
  # Execute matched-budget same-review controls, which keep only the apparent board.
  for z in itertools.islice(map(tuple,np.argwhere(A.X<0)),M):A.ask(z)
  assert int((A.X>=0).sum())==C+M and int(((A.X>=0)&(A.X!=truth)).sum())<=7
  yield label,U,C,int(rng.integers(24*k))
def context(V,U):
 k=U.shape[1];z=V.argsort(1);actual=np.take_along_axis(z,U,axis=1)
 token=np.sort(actual,axis=0)[7]
 assert sorted(token.tolist())==list(range(k))
 A=V[:,token]
 h=structure(k)[0]
 diff=np.flatnonzero((alternatives(U)==A[None]).all((1,2)));assert len(diff)==1
 return int(diff[0]),z
def env(W,z,law,r):
 mism=[i for i in range(len(W.tests))if (lambda v,a,w,b:z[v,a]!=z[w,b])(*W.pair(i))]
 false=None
 if law=='erase':false=W.pair(mism[0] if mism else 0)
 if law=='random':false=W.pair(r)
 source=np.hstack([W.U,W.extra]).argsort(1)if law=='shared'else z
 def ask(q):
  v,a,w,b=q;assert v//8==w//8 and v!=w
  return bool(source[v,a]==source[w,b])^(q==false or q[2:]+q[:2]==false)
 return ask
def pad(W,Q,seen,M):
 # Additional checks have no influence after reporting. Within each apparent group the
 # seven possible partners per view leave enough unasked pairs to exhaust the budget.
 bits=[]
 for v in range(16):
  for w in range(v+1,8*(v//8+1)):
   for a in range(W.k):
    if len(seen)==M:return bytes(bits)
    q=(v,int(W.U[v,a]),w,int(W.U[w,a]))
    if q not in seen and q[2:]+q[:2] not in seen:
     bits.append(int(Q(q)));seen.add(q)
 raise ValueError('padding')
def task(i,base=D):
 with np.load(base/('r%03d.npz'%i))as f:V=f['v'];R=f['r']
 N=R.argmin(-1);k=V.shape[1]-4;M=24*k+9
 rows=[];paths=[]
 for case,U,C,r in generate(i,R,V):
  W=Watch(U,N);truth,z=context(V,U);H=W.panel;po=W.pool
  wrong=int(not np.array_equal(H[0],H[truth]));poolwrong=int(not np.array_equal(po[0],po[truth]))
  assert (truth==0)==(case=='clean')
  harmful=sum(any(not W.eq[0][0]&bit(j)for j in range(t,t+4))for t,x in enumerate(W.h)if x[2]==k)
  assert len(W.h)==1+16*(4*k+k*(k-1)//2)
  for law in ['clean','erase','random','shared']:
   Q=env(W,z,law,r)
   for policy in ['old','fixed','split','focus']:
    if policy=='old':hist=[];stop=[0,0];got=[0,0];padding=b''
    else:
     hist,stop,got,seen=W.solve(policy,Q)
     padding=pad(W,Q,seen,M);assert len(seen)==M==len(hist)+len(padding)
    wp=int(not np.array_equal(H[got[0]],H[truth]));wo=int(not np.array_equal(po[got[1]],po[truth]))
    if law!='shared'and policy!='old':assert not(wp or wo)
    if law=='shared' or policy=='old':assert (wp,wo)==(wrong,poolwrong)
    paths.append([i,case,law,policy,hist,got,hashlib.sha256(padding).hexdigest()])
    rows.append(dict(roster=i,case=case,law=law,policy=policy,k=k,C=C,paid=C+M,panelStop=stop[0],poolStop=stop[1],panelWrong=wp,poolWrong=wo,
     apparentWrong=wrong,apparentPoolWrong=poolwrong,directions=int(np.any(H[truth]!=H[0],-1).sum()),
     strict=int(((H[truth]*H[0])<0).any(-1).sum()),sensitive=harmful,active=16*k,truth=truth,alternatives=len(W.h)-1))
 return rows,paths
def save(p,rows):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(out=D,base=D,limit=None):
 start=time.time();rows=[];paths=[]
 for i in range(limit or json.loads((base/'Cohort.json').read_text())['rosters']):
  a,b=task(i,base);rows+=a;paths+=b
  if i%10==0:print(i,len(rows),round(time.time()-start,1),flush=True)
 save(out/'Cases.csv',rows)
 (out/'Paths.json').write_text(json.dumps(paths,separators=(',',':')))
 counts=collections.defaultdict(collections.Counter)
 for a in rows:
  M=24*a['k']+9
  for t in range(M+1):
   c=counts[a['k'],a['case'],a['law'],a['policy'],t];c['paid']+=a['C']+t
   for obj in ['panel','pool']:
    state='Hold' if t<a[obj+'Stop'] else ('Wrong' if a[obj+'Wrong'] else 'Correct')
    c[obj+state]+=1
 result=[]
 for (k,case,law,p,t),c in sorted(counts.items()):
  assert len({counts[k,case,law,pol,t]['paid']for pol in ('fixed','focus','split','old')})==1
  result.append(dict(k=k,case=case,law=law,policy=p,t=t,paid=c['paid'],**{o+s:c[o+s] for o in ['panel','pool']for s in ['Correct','Wrong','Hold']}))
 save(out/'Budgets.csv',result);print('passed',len(rows),len(result),flush=True)
if __name__=='__main__':run()
