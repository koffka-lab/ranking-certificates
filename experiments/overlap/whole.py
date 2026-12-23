"""Exploratory whole-record control. Reconstruct each person's fragment chain by packet equality alone."""
import numpy as np,hashlib,sys,json,csv,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import trials,model
from engine import Paid
def tracks(T,U):
 q,k=U.shape;n=k+4
 Z=np.zeros((q,n),int)
 for o in (0,8):
  Z[o]=np.r_[U[o],model.spares(U)[o]]
  for v in range(o,o+7):
   l,r=T[v-(o//8)]
   mat=l[:,None]==r[None]
   assert np.all(mat.sum(0)==1)and np.all(mat.sum(1)==1)
   Z[v+1]=mat.argmax(-1)[Z[v]]
 assert np.array_equal(U,Z[:,:k])
 return Z
def levels(A,R):
 # Direct totals over all panels.
 e,f=np.triu_indices(5,1)
 H=[]
 for j in range(64):
  u=A[:,j//8];v=A[:,8+j%8]
  t=(R[0,j]==1).transpose(1,2,0);s=(R[1,j]==1).transpose(2,1,0)
  H.extend([t[u,v].sum(1),s[u,v].sum(1)])
 H=np.stack(H,1)
 return np.sign(H[...,e]-H[...,f]),np.sign(H.sum(1)[:,e]-H.sum(1)[:,f])
def worlds(Z):
 k=Z.shape[1]-4;ans=[Z[:,:k].copy()]
 for side in [0,8]:
  for a in range(k):
   for b in range(k,k+4):
    m=Z[:,:k].copy();m[side:side+8,a]=Z[side:side+8,b];ans.append(m)
 # A transposition on either side gives the same cross-visit matching.
 for a,b in itertools.combinations(range(k),2):
  m=Z[:,:k].copy();m[:8,[a,b]]=m[:8,[b,a]];ans.append(m)
 return np.stack(ans)
def run(out=D,p=D):
 data=[]
 for i in range(67):
  with np.load(p/('p%02d.npz'%i))as f:R,V,T=f['r'],f['v'],f['t'][1]
  rng=np.random.default_rng(895000+i)
  n=V.shape[1];k=n-4
  true,pooled=levels(V[None,:,:k],R)
  order=np.argsort((R[0].sum(1)+R[1].sum(1).transpose(0,2,1)).reshape(64,-1),kind='stable')
  for side in (0,8):
   for op in ('move','swap'):
    x=V[:,:k].copy();a=int(rng.integers(k))
    if op=='move':x[side:side+8,a]=V[side:side+8,int(rng.integers(k,n))]
    else:
     b=int(rng.choice([t for t in range(k)if t!=a]))
     x[side:side+8,[a,b]]=x[side:side+8,[b,a]]
    truth=model.board(x,n);Y=truth.copy()
    for j,e in enumerate(rng.permutation(64)[:7]):
     row,col=rng.choice(np.argwhere(truth[e]==(j%2==0)));Y[e,row,col]=not Y[e,row,col]
    B=Paid(Y);U=model.apparent(B,order)
    assert np.array_equal(model.board(U,n),truth)
    C=int((B.X>=0).sum());total,_=trials.shared(U,C)
    Z=tracks(T,U)
    A=worlds(Z);H,P=levels(A,R)
    # independent reference correspondence and order
    identity=V.argsort(1)[np.arange(16)[None,:,None],A]
    ref=np.flatnonzero(((identity[:,0,None,:]==identity)&(identity<k)).all((1,2)))
    assert len(ref)==1 and np.array_equal(H[ref],true)and np.array_equal(P[ref],pooled)
    stable=H.min(0)==H.max(0);pool=P.min(0)==P.max(0)
    assert (H[0][stable]==true[0][stable]).all() and (P[0][pool]==pooled[0][pool]).all()
    wrong=int(np.any(true!=H[0]));pw=int(np.any(pooled!=P[0]))
    data.append(['gait'if i<3 else 'ecg',i,side,op,C,total,len(A),wrong,pw,int(stable.all()),int(pool.all()),int(stable.all(1).sum()),int(stable.sum()),int(pool.sum())])
 with (out/'Whole.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('cohort roster side operation C paid feasible sharedWrong pooledWrong full pooled panels signs pooledSigns'.split());w.writerows(data)
 for cohort in ['gait','ecg']:
  a=[r[4:]for r in data if r[0]==cohort];print(cohort,len(a),np.sum(a,axis=0))
if __name__=='__main__':run()
