"""Separate assignment-cost and hit checks for all candidates. Inputs reuse the acquisition simulator."""
from pathlib import Path
import sys,csv,json,itertools,hashlib,time
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import trials
from check import direct
perms=np.array(list(itertools.permutations(range(4))))
def layout(V):
 k=V.shape[-1]
 x=V[0];views=np.arange(16)[None,:,None]
 # Unused slots computed independently via inverse membership.
 M=np.ones((len(V),16,k+4),dtype=bool)
 M[np.arange(len(V))[:,None,None],views,V]=False
 reserves=np.where(M)[-1].reshape(len(V),16,4)
 rc=[]
 for t in [*range(7),*range(8,15)]:
  # compute a unique index for each possible pair of four-spare sets
  a=reserves[:,t:t+2].reshape(-1,8)
  _,pos,inv=np.unique(np.ascontiguousarray(a).view('V64').ravel(),return_index=True,return_inverse=True)
  rc.append((t,a[pos,:4],a[pos,4:],inv))
 return rc
def distance(V,rc,F):
 cost=np.zeros(len(V),np.int16);rest=cost.copy()
 for e,(t,x,y,ix)in enumerate(rc):
  a,b=F[e]
  cost+=np.sum(a[V[:,t]]!=b[V[:,t+1]],axis=1).astype('i2')
  price=np.min(np.sum(a[x][:,None,:]!=b[y][:,perms],axis=2),axis=1)
  rest+=price[ix].astype('i2')
 return cost,cost+rest
def run(path=D):
 start=time.time();rows=iter(csv.DictReader((path/'Results.csv').open()))
 log=iter(json.loads((path/'Records.json').read_bytes()))
 count=cases=evals=rivals=tests=0
 for i in range(67):
  with np.load(path/('p%02d.npz'%i))as f:R=f['r']
  for j,kind,rep,label,U,C,total,trace,N,K,F,key,v,a in trials.boardcase(i,path):
   record=next(log)
   assert record[:9]==[j,rep,label,C,total,trace,key,v,a]
   logs=iter(record[-1]);cases+=1
   V,_,_,_,_,H,P=direct(U,R);rivals+=len(H)-1
   X=K.argsort(1)[np.arange(16)[:,None],V[key]]
   assert np.all(X==X[0]) and sorted(X[0].tolist())==list(range(len(X[0])))
   rc=layout(V)
   def inspect(rule,width,error,L):
    row=next(rows)
    assert (row['cohort'],int(row['roster']),int(row['rep']),row['attack'],int(row['view']),int(row['C']),int(row['paid']),int(row['width']),row['law'],row['rule'])==(kind,i,rep,label,v,C,total,width,error,rule)
    J=np.where(L)[0]
    if not len(J):expected=[-1]+[0]*8
    else:
     orders=H[J];s=orders.min(0)==orders.max(0);d=s.all(-1)
     e=d&np.any(orders[0]!=H[key],-1)
     pooled=(P[J].min(0)==P[J].max(0)).all()
     expected=[J[0],len(J),int(d.all()),int(d.all()and e.any()),int(pooled),int(pooled and np.any(P[J[0]]!=P[key])),d.sum(),e.sum(),s.sum()]
    assert list(map(int,list(row.values())[-9:]))==expected
   inspect('shared',0,'absent',np.arange(len(H))==0)
   inspect('envelope',0,'absent',np.ones(len(H),bool));count+=2
   for w,T in enumerate(F,1):
    for law,B in trials.variants(T,U,K,v,a,label):
     active,cost=distance(V,rc,B)
     digest=hashlib.sha256(np.stack([active,cost]).tobytes()).hexdigest()
     assert next(logs)==[w,law,int(cost[key]),digest]
     if law!='joint':
      assert cost[key]==int(law=='single')
     inspect('strict',w,law,cost==0)
     inspect('returners',w,law,active<=1)
     inspect('complete',w,law,cost<=1)
     count+=3;evals+=len(H);tests+=sum(len(d[1])*24 for d in rc)
   assert next(logs,None)==None
  if i%10==0:print('roster',i,round(time.time()-start,2),flush=True)
 assert next(rows,None)==next(log,None)==None
 result=dict(trials=cases,rivals=rivals,candidateCosts=evals,permutations=tests,rows=count)
 print(result,flush=True);return result
if __name__=='__main__':
 x=run()
 if '--record'in sys.argv:(D/'Checked.json').write_text(json.dumps(x,indent=2))
 else:assert x==json.loads((D/'Checked.json').read_bytes())
