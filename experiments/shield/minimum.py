"""Exploratory exact all-consistent branch optimum for positive within-exam comparisons."""
from pathlib import Path
import numpy as np,sys,json,collections,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from trial import generate,save
from model import Watch,bit
def count(d):
 a=d.count(2);b=d.count(1)
 return max((sum(d)+1)//2,2*(a>0),3*(a==2))
def local():
 # independent DP over all simple graphs, keeping degrees capped at two
 cost={(0,)*8:()}
 for i,j in itertools.combinations(range(8),2):
  for d,edges in list(cost.items()):
   g=list(d);g[i]=min(2,g[i]+1);g[j]=min(2,g[j]+1)
   z=tuple(g)
   if z not in cost or len(cost[z])>len(edges)+1:cost[z]=edges+((i,j),)
 for i in range(8):
  for g in sorted(list(itertools.product(range(3),repeat=8)),reverse=True):
   if not g[i]:continue
   z=g[:i]+(g[i]-1,)+g[i+1:]
   if g in cost and (z not in cost or len(cost[z])>len(cost[g])):cost[z]=cost[g]
 assert len(cost)==3**8 and all(count(d)==len(t) for d,t in cost.items())
 return cost
def exact(W,cost):
 k=W.k;groups=[[0]*8 for _ in range(2*k)];edges=set();allbad=[]
 for i,(v,a,b) in enumerate(W.h):
  if W.eq[0][0]&bit(i):continue
  g=k*(v//8);u=v%8
  if b>=k:groups[g+a][u]=2
  else:edges.add((g+a,g+b,u))
  allbad.append((g+a,g+b if b<k else None,u))
 e=[(i,j,u)for i,j,u in sorted(edges)if not groups[i][u] and not groups[j][u]]
 def price():return sum(count(x)for x in groups)
 start=price();best=16*k+1;plan=None;nodes=0
 def search():
  nonlocal best,plan,nodes
  nodes+=1
  if price()>=best:return
  for i,j,u in e:
   a,b=groups[i][u],groups[j][u]
   if a+b<2:
    for w in range(a,3-b):
     groups[i][u]=w;groups[j][u]=2-w;search()
    groups[i][u]=a;groups[j][u]=b
    return
  best=price();plan=[cost[tuple(d)]for d in groups]
 search()
 assert sum(map(len,plan))==best
 degrees=np.zeros((2*k,8),int)
 for a,T in enumerate(plan):
  assert len(T)==len(set(T))
  for u,v in T:degrees[a,u]+=1;degrees[a,v]+=1
 for i,j,u in allbad:assert degrees[i,u]+(0 if j==None else degrees[j,u])>=2
 return dict(sensitive=sum(x.count(2)for x in groups),harmful=len(allbad),freeEdges=len(e),base=start,minimum=best,regular=16*k,nodes=nodes),plan
def run(out=D,source=D):
 cost=local();rows=[];paths=[]
 for j in range(78):
  with np.load(source/('r%03d.npz'%j))as f:R=f['r'];V=f['v']
  for case,X,C,_ in generate(j,R,V):
   W=Watch(X,R.argmin(-1));z,plan=exact(W,cost)
   rows.append(dict(roster=j,case=case,**z));paths.append(plan)
 save(out/'Minimum.csv',rows)
 (out/'Witnesses.json').write_text(json.dumps(paths,separators=(',',':')))
 for P in [rows,[b for b in rows if b['case']=='clean']]:
  print(len(P),{k:sum(z[k]for z in P)for k in z},sum(b['minimum']<b['regular']for b in P),sum(b['minimum']>b['base']for b in P))
if __name__=='__main__':run()
