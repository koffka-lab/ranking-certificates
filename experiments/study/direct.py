"""CPU cross-check of paid transcripts at the first panel certificate.
No imports from the acquisition algorithm or the sensitivity routine.
"""
from pathlib import Path
import numpy as np,csv,json,itertools
D=Path(__file__).resolve().parent
def load(f):return list(csv.DictReader((D/f).open()))
def run():
 rows=load('Cases.csv');tr=json.loads((D/'Paths.json').read_bytes());b=load('Budgets.csv')
 assert len(rows)==len(tr)==782 and len(b)==len(rows)*33
 n=0;tested=0
 for r in range(8):
  with np.load(D/f'panel{r}.npz')as data:
   M=data['truth'];left=data['left']==1;right=data['right']==1
  k=int(M[0].sum());X,Y=np.nonzero(M[0])
  L=np.array([M[j][:,Y].argmax(0)for j in range(0,64,8)])
  R=np.array([M[j][X].argmax(1)for j in range(8)])
  a=M.shape[1];s=a-k
  assert M[np.arange(64).reshape(8,8,1),L[:,None,:],R[None,:,:]].all()
  def extra(U):return np.array([np.setdiff1d(np.arange(a),v)for v in U])
  A=extra(L);B=extra(R)
  H=np.stack([(left&M[:,None]).sum((2,3)),(right&M[:,None].swapaxes(-1,-2)).sum((2,3))],1)
  def signs(h):return np.sign(h[...,None,:]-h[...,None])
  base=signs(H);total=signs(H.sum((0,1)))
  def events():
   for l,u in itertools.product(range(-1,8),repeat=2):
    if l==u==-1:continue
    p,x,y=map(np.ravel,np.meshgrid(range(k),range(s)if l>=0 else [0],range(s)if u>=0 else [0],indexing='ij'))
    z=np.flatnonzero((np.arange(64)//8==l)|(np.arange(64)%8==u));e=z[:,None]
    old=L[e//8,p];before=R[e%8,p]
    new=np.where(e//8==l,A[l,x],old);after=np.where(e%8==u,B[u,y],before)
    def cell(i,j):return e*a*a+i*a+j
    def v(i,j):return np.stack([left[e,:,i,j],right[e,:,j,i]],2).astype('i2')
    delta=v(new,after)-v(old,before)
    compare=signs(H[z,None]+delta);pooled=signs(H.sum((0,1))+delta.sum((0,2)))
    yield np.concatenate([cell(old,before),cell(new,after)],0).T,z,(base[z,None]!=compare).any((-1,-2)),(base[z,None]*compare<0).any((-1,-2)),(pooled!=total).any((-1,-2)),(pooled*total<0).any((-1,-2))
  changes=list(events())
  assert sum(len(t[0])for t in changes)==k*(16*s+64*s*s)
  for i,(row,t)in enumerate(zip(rows,tr)):
   if int(row['roster'])!=r:continue
   initial=np.unpackbits(np.frombuffer(bytes.fromhex(t['paid']),np.uint8))[:M.size].reshape(M.shape).astype(bool)
   assert int(initial.sum())==int(row['C'])
   Y=M.copy()
   for p in t['cells']:Y[tuple(p)]=not Y[tuple(p)]
   assert (Y!=M).sum()==int(row['errors'])
   lines=b[i*33:(i+1)*33]
   for step in range(11):
    v=[z for z in lines if int(z['t'])==step]
    assert len(v)==3 and len(set(z['paid']for z in v))==1
    if row['design']!='deny8':assert int(v[0]['paid'])==int(row['C'])+step
   if row['design']=='move16':
    out=np.stack([(left&Y[:,None]).sum((2,3)),(right&Y[:,None].swapaxes(-1,-2)).sum((2,3))],1)
    assert all(z['panel']==('ok'if np.array_equal(signs(out),base)else'wrong')and z['pool']==('ok'if np.array_equal(signs(out.sum((0,1))),total)else'wrong') for z in lines)
    continue
   if row['design']=='deny8':
    assert all(z['panel']==z['pool']=='hold'for z in lines);continue
   n+=1
   paid=initial.copy()
   for a1,a2,a3,val in t['paths']['adaptive'][:int(row['adaptive'])]:
    assert not paid[a1,a2,a3]and Y[a1,a2,a3]==val;paid[a1,a2,a3]=True
   err=(M!=Y)&paid
   assert int(err.sum())<=7 and int(row['bound'])>8
   delta=(paid.astype(int)-2*err).ravel()
   dirs=np.zeros((64,2),bool);inv=dirs.copy();P=V=False
   for cells,z,ch,rv,p1,v1 in changes:
    cost=int(err.sum())+delta[cells].sum(1)
    tested+=len(cost)
    assert not ch[:,cost<=7].any()
    sel=cost<=8
    if sel.any():
     dirs[z]|=ch[:,sel].any(1);inv[z]|=rv[:,sel].any(1)
     P|=p1[sel].any();V|=v1[sel].any()
   assert list(map(int,[dirs.sum(),inv.sum(),P,V]))==[int(row[h])for h in ('dirs','strict','pool','poolrev')]
 stats=dict(within=n,alternativeComparisons=tested,pairedBudgetRows=len(b),outside=len(rows)-n)
 print(stats);Path('Direct.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
