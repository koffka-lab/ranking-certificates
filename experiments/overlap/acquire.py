from pathlib import Path
import sys,itertools,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shield'))
from model import board,apparent,structure,alternatives
from engine import Paid
def generate(i,R,V,rep):
 k=len(V[0])-4;n=k+4;rng=np.random.default_rng(878000+16*i+rep)
 p=R[0].sum(1)+R[1].sum(1).transpose(0,2,1)
 P=np.argsort(p.reshape(64,-1),kind='stable')
 for label in ['clean','move','rank','swap']:
  B=V[:,:k].copy()
  v=rep if i<3 else int(rng.integers(16));a=int(rng.integers(k))
  if label!='clean':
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
   row,col=rng.choice(np.argwhere(truth[e]==(j%2==0)));Y[e,row,col]=not Y[e,row,col]
  assert (Y!=truth).sum()==7
  A=Paid(Y);U=apparent(A,P)
  assert np.array_equal(board(U,n),truth)
  C=int((A.X>=0).sum())
  assert int(((A.X>=0)&(A.X!=truth)).sum())<=7
  yield label,U,C,v,a
def context(V,U):
 k=U.shape[1];z=V.argsort(1);actual=np.take_along_axis(z,U,axis=1)
 token=np.sort(actual,axis=0)[7]
 assert sorted(token.tolist())==list(range(k))
 A=V[:,token]
 h=structure(k)[0]
 diff=np.flatnonzero((alternatives(U)==A[None]).all((1,2)));assert len(diff)==1
 return int(diff[0]),z
