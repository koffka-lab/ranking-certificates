"""Exploratory packet graph comparison. Slot-only data go into the certificate."""
from pathlib import Path
import numpy as np,json,hashlib,sys,time,csv
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import trials,guard,model
def plan(U,E):
 A=model.alternatives(U);Z=guard.reserve(A);edges=[]
 for v,w in E:
  ix=np.r_[0,np.flatnonzero((A[:,v]!=U[v]).any(1)|(A[:,w]!=U[w]).any(1))]
  edges.append((ix,A[ix,v],A[ix,w],Z[ix,v],Z[ix,w]))
 return edges
def cases(E,T,U,V,v,a,label):
 yield 'intact',T
 person=V.argsort(1)[np.arange(16)[:,None],U]
 col=int(np.where(np.sort(person,axis=0)[7]==a)[0].item())
 x=int(U[v,col]);y=int(V[v,a]);assert (x==y)==(label=='clean')
 following=np.flatnonzero(E[:,0]==v)
 j=int(following[0]if len(following)else np.flatnonzero(E[:,1]==v)[0])
 side=int(E[j,1]==v);w=E[j,1-side]
 new=T[j,1-side,U[w,col]]
 if new==T[j,side,x]:new=next((b for b in T[j,side]if b!=new),V.shape[1])
 B=T.copy();B[j,side,x]=new
 assert np.count_nonzero(T!=B)==1
 yield 'single',B
 if label!='clean':
  B=T.copy()
  for j,d in np.argwhere(E==v):B[j,d,[x,y]]=B[j,d,[y,x]]
  yield 'joint',B
def solve(out=D,base=D):
 start=time.time();rows=[]
 for i in range(67):
  with np.load(base/('e%02d.npz'%i))as f:data=dict(f)
  for i,kind,rep,label,U,C,total,trace,N,V,F,key,v,a in trials.boardcase(i,base):
   eq,H,P=model.orders(U,N)
   for mode in ('extra','ring','double'):
    E,T=data[mode+'E'],data[mode]
    collision=sum(len(p[0])-len(set(p[0]))for p in T)
    edges=plan(U,E)
    for law,B in cases(E,T,U,V,v,a,label):
     active,cost=guard.costs(edges,B)
     assert cost[key]==(law=='single')or law=='joint'
     o=trials.outcome(H,P,cost<=1,key)
     rival=int(np.min(np.delete(cost,key)))
     if mode!='extra'and collision==0 and law!='joint':
      assert rival>=4-int(law=='single') and o[1]==1
     if law!='joint':assert o[3]==o[5]==o[7]==0
     rows.append([kind,i,rep,label,v,total,mode,law,int(collision),rival,hashlib.sha256(cost.tobytes()).hexdigest(),*o])
  if i%12==0:print(i,round(time.time()-start,2),flush=True)
 with (out/'Followup.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('cohort roster rep attack view paid mode law collision nearest digest chosen live full wrong pooled poolWrong directed errors bits'.split());w.writerows(rows)
 print('PASS',len(rows),flush=True)
if __name__=='__main__':solve()
