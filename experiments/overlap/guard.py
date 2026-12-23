"""No access to source IDs, clean keys, corrupted coordinates or outcomes."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shield'))
import model
cuts=tuple([*range(7),*range(8,15)])
def reserve(A):
 m,q,k=A.shape
 # Each row is injective. Complement by forced slot usage.
 h=np.ones((m,q,k+4),dtype=bool)
 np.put_along_axis(h,A,False,axis=-1)
 return np.where(h)[2].reshape(m,q,4)
def maps(U):
 A=model.alternatives(U)
 Z=reserve(A);edges=[]
 for j,v in enumerate(cuts):
  # Only candidates supported on a neighboring view can change this cut.
  ind=np.flatnonzero((A[:,v:v+2]!=U[v:v+2]).any((1,2)))
  idx=np.r_[0,ind]
  edges.append((idx,A[idx,v],A[idx,v+1],Z[idx,v],Z[idx,v+1]))
 return edges
def costs(edges,F):
 n=1+max(e[0].max()for e in edges);active=np.zeros(n,dtype='i2');rest=active.copy()
 assert F.shape[:2]==(len(edges),2)
 for j,(idx,u,v,r,s)in enumerate(edges):
  a,b=F[j]
  d=np.count_nonzero(a[u]!=b[v],axis=1)
  l,t=a[r],b[s]
  # Consume coincident equal symbols with multiplicity.
  rank=((l[:,:,None]==l[:,None,:])&np.tri(4,dtype=bool)).sum(-1)
  supply=(l[:,:,None]==t[:,None,:]).sum(-1)
  z=(rank>supply).sum(-1)
  active+=d[0];active[idx]+=d-d[0]
  rest+=z[0];rest[idx]+=z-z[0]
 return active,active+rest
def decide(H,P,keep):
 valid=np.flatnonzero(keep)
 if not valid.size:return None,None,None,None
 panel=H[valid];pool=P[valid];p=panel[0]
 agree=(panel==p).all(0);complete=agree.all(-1).reshape(-1)
 return int(valid[0]),complete,agree,(pool==pool[0]).all(0)
