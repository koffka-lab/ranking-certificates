"""Earlier participants, retrospective only, budgets cross-checked against prior mixed experiment."""
import sys,hashlib,json,itertools,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D));import rule
P=D.parent/'overlap'
sys.path.insert(0,str(P))
import combined,trials
def streams():
 for i in range(67):
  with np.load(P/('p%02d.npz'%i))as f:R=f['r']
  for j,kind,rep,label,U,C,total,trace,N,V,F,key,v,a in trials.boardcase(i,P):
   if label=='clean':yield j,rep,'control',label,U,total,R,V
 for i,side,tag,U,C,total,R,V,a in combined.allwhole(P):
  yield i,side,'whole',tag,U,total,R,V
def run(p=D):
 records={(int(z['roster']),int(z['rep']),z['change'],z['attack']):z for z in csv.DictReader((P/'Mixed.csv').open())if z['law']=='intact' and z['change'] in ('control','whole')}
 rows=[]
 for i,rep,part,tag,U,paid,R,V in streams():
  ref=records[i,rep,part,tag];assert paid==int(ref['paid'])
  L=np.stack([s[:,s[0].argsort()]for s in np.split(V,2)])
  k=U.shape[1];n=V.shape[1]
  B=rule.tables(R,L);m=U[[0,8]].T
  A=rule.candidates(m,n);H,G=rule.orders(A,B);h,g=rule.groups(A,H,G)
  truth=sorted(map(tuple,V[[0,8],:k].T.tolist()))
  q=next(u for u,z in enumerate(A)if sorted(map(tuple,z.tolist()))==truth)
  x,y=A.astype('i8').transpose(2,0,1)+1
  t=sum(((x**j*y).sum(1)%31)*32**(j-1)for j in range(1,4))
  for b in (0,5,10,15):
   a,pool,live=rule.decision(rule.keep(t,t[q],b),h,g)
   assert a in [-1,h[q]]and pool in [-1,g[q]]
   if b==0:assert int(a>=0)==int(ref['full'])and int(pool>=0)==int(ref['pool'])
   rows.append([i,rep,part,tag,paid,b,live,int(a>=0),int(pool>=0)])
 assert len(records)==380 and len(rows)==1520
 with (p/'Retrospective.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('roster rep scenario operation paid bits live full pooled'.split());w.writerows(rows)
 for d in ['control','whole']:
  print(d,[sum(z[-2]for z in rows if z[2]==d and z[5]==b)for b in (0,5,10,15)])
if __name__=='__main__':run()
