"""Independent, post hoc review of the local T-BIOM follow-up experiment.
Run with Python 3.12 and NumPy, from a directory containing the extracted
private bundle, or from the directory holding this program.
Only aggregate statistics are printed. All inputs are read-only.
The comparison rule tests the slot whose binary answer would separate the
most pairs of live candidates with DIFFERENT output labels if answered
truthfully. It keeps the paper's exact feasibility updates and stopping test.
It assigns equal weight to each pair. This is not an implementation of EC2.
Primary ties use stored candidate order (first available physical entry per
candidate). Also evaluate coordinate order, and adverse ties for depth.
No changes to acquisition, response array, candidate list or class partition.
This evaluates a scheduling question only. Realized costs use simulated replies.
"""
import csv,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
assert __debug__
import json, numpy as np, itertools as it, hashlib, statistics
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
def classes(r,g):
 return len(set(l for t,l in zip(r,g) if t))
def step(r,i,b):return tuple(max(0,x-((i==j)!=bool(b))) for j,x in enumerate(r))
@lru_cache(None)
def depth(r,u,g):
 if classes(r,g)<2:return 0,0,0,0,0
 opts=[];greedy=[]
 for i in range(len(r)):
  if r[i] and u[i]:
   v=tuple(n-(j==i)for j,n in enumerate(u))
   opts.append(tuple(1+max(pair)for pair in zip(*(depth(step(r,i,b),v,g) for b in (0,1)))))
   greedy.append((sum(w>0 and j!=i and g[j]!=g[i] for j,w in enumerate(r)),-i))
 assert opts
 return min(t[0] for t in opts), max(t[1] for t in opts),opts[greedy.index(max(greedy))][2],max(t[3] for t,z in zip(opts,greedy) if z[0]==max(greedy)[0]),min(t[4] for t,z in zip(opts,greedy) if z[0]==max(greedy)[0])
def plan(s,u,g):
 # enumerate all allocations with minimum total, use first in lexicographic order
 valid=[z for z in it.product(*(range(x+1)for x in u)) if all(z[i]+z[j]>=s[i]+s[j]-1 for i,j in it.combinations(range(len(s)),2) if g[i]!=g[j])]
 return min(valid,key=lambda x:(sum(x),x))
def pts(h):
 a=np.frombuffer(bytes.fromhex(h),'u1').reshape((16,-1))
 return {(8*i+j,int(x),int(y)) for i in range(8)for j in range(8)for x,y in zip(a[i],a[j+8])}
def choose(r,g,free,tie):
 available=[i for i in range(len(r)) if r[i] and free[i]]
 def priority(i):
  score=sum(w>0 and g[j]!=g[i] for j,w in enumerate(r))
  return -score, free[i][0] if tie=='coordinate' else i
 return min(available,key=priority)
def simulate(s,g,lists,answer,tie,idx):
 free=list(map(list,lists))
 r=s;steps=0
 while classes(r,g)>1:
  i=choose(r,g,free,tie)
  coord=free[i].pop(0)
  r=step(r,i,answer(coord))
  assert r[idx]>0
  steps+=1
 return steps
def structure(s,u,g):
 groups=Counter(g)
 repeated=[k for k,v in groups.items() if v>1]
 if not repeated:return 'distinct'
 if len(repeated)>1:return 'multiple'
 k=repeated[0]
 w=sorted([x for x,v in zip(s,g) if v==k],reverse=True)[1]
 return 'sufficient' if all(b-x>=w for x,b,v in zip(s,u,g) if v!=k) else 'other'
summary=defaultdict(Counter)
def record(tag,s,u,g,z):
 optimum,_,rule,pessimistic,optimistic=z
 category=structure(s,u,g)
 if category in ('distinct','sufficient'):assert pessimistic==optimum
 assert optimum<=optimistic<=rule<=pessimistic
 v=summary[tag,category]
 for name,val in [('n',1),('A',optimum),('indexed',rule),('adverse',pessimistic),('best_tie',optimistic),('indexed_losses',rule>optimum),('adverse_losses',pessimistic>optimum),('best_tie_losses',optimistic>optimum)]:
  v[name]+=val
working=Counter()
buckets=defaultdict(Counter)
rosters=defaultdict(Counter)
cols=('adaptive','prefix','reverse','rr','short','long','min','max','uniform')

for a in range(16):
 t='gait%02d'%a
 p=Path('large')
 for k,h in json.loads((p/'proof'/(t+'.seal')).read_bytes()).items():assert hashlib.sha256((p/k).read_bytes()).hexdigest()==h
 with np.load(p/'input'/(t+'_ranks.npz')) as dat:
  left=dat['left'].argmin(3).transpose(0,2,1)
  right=dat['right'].argmin(3).transpose(0,2,1)
 truth=np.load(p/'input'/(t+'_key.npz'))['truth']
 runs=json.loads((p/'proof'/(t+'.json')).read_bytes())
 jobs=json.loads((p/'input'/(t+'_plans.json')).read_bytes())['jobs']
 masks=np.load(p/'proof'/(t+'.npz'))['mask']
 assert len(runs)==len(jobs)==len(masks)
 for ix,(run,job)in enumerate(zip(runs,jobs)):
  working['initial']+=run['initial'];working['cases']+=1
  if len(run['W'])<2:continue
  working['ambiguous']+=1
  des='ordinary'if ix<32 else'targeted'
  mask=np.unpackbits(masks[ix])[:truth.size].reshape(truth.shape).astype(bool)
  assert run['initial']==int(mask.sum())
  sets=list(map(pts,run['W']));common=set.intersection(*sets)
  lists=[sorted(z for z in x-common if not mask[z])for x in sets]
  override={(e,i,j):bool(b)for e,i,j,b in job['force']}
  def answer(z):return int(override.get(z,truth[z]))
  s,u=tuple(run['s']),tuple(run['u'])
  assert tuple(map(len,lists))==u
  # Rebuild the output partitions directly from rank-one nominations. Check
  # weights against the paid mask with all overrides applied.
  Y=truth.copy()
  for coord,b in override.items():Y[coord]=b
  purchased=int(np.count_nonzero(mask & Y))
  H=[]
  for i,mapkey in enumerate(run['W']):
   M=np.frombuffer(bytes.fromhex(mapkey),'u1').reshape((16,-1))
   x,y=M[:8].repeat(8,0),np.tile(M[8:],(8,1))
   edges=np.arange(64)[:,None]
   seen=mask[edges,x,y]
   cost=purchased+int(seen.sum())-2*int((seen & Y[edges,x,y]).sum())
   assert s[i]==8-cost
   H.append(np.stack([(left[edges,x]==y[...,None]).sum(1),(right[edges,y]==x[...,None]).sum(1)]))
  H=np.array(H)
  S=range(len(s))
  for target in ('panel','pooled'):
   m=run[target];g=tuple(m['g'])
   hits=H if target=='panel' else H.sum((1,2))
   ix1,ix2=np.triu_indices(7,1)
   signs=np.sign(hits[...,ix1]-hits[...,ix2])
   for c,d in it.combinations(S,2):
    assert (g[c]==g[d])==np.array_equal(signs[c],signs[d])
   if len(set(g))==1:continue
   v=buckets[(target,des)]
   v['disputed']+=1;z=plan(s,u,g)
   assert sum(z)==m['B']
   best,worst,gr,grw,grb=depth(s,u,g)
   record(target,s,u,g,(best,worst,gr,grw,grb))
   assert grw==best==m['A']
   v['A']+=best;v['B']+=sum(z);v['worst']+=worst;v['choices']+=best!=worst;v['strict']+=best<sum(z)
   v['worst_greedy_ties']+=grw;v['subopt_tie_count']+=grw>best
   v['greedy_worst']+=gr;v['no_greedy_penalty']+=gr==best
   bits=[[answer(c)for c in l]for l in lists]
   def cost(seq,check=False):
    r=s
    for l,(i,j) in enumerate(seq,1):
     if check:assert list(lists[i][j])+[bits[i][j]]==m['prefix'][l-1]
     r=step(r,i,bits[i][j])
     if classes(r,g)==1:return l
    raise AssertionError()
   def blocks(order,check=False):
    return cost([(i,j)for i in order for j in range(z[i])],check)
   actual=blocks(S,True)
   assert actual==len(m['prefix'])
   rr=cost([(i,j) for j in range(max(z)) for i in S if j<z[i]])
   all_orders=[blocks(js)for js in it.permutations(S)]
   ad=len(m['adaptive'])
   # Validate the original adaptive log and the remaining candidates on replay.
   ref=[i for i,c in enumerate(sets)if all(truth[q] for q in c)]
   assert len(ref)==1
   r=s;seen=set()
   for *coord,b in m['adaptive']:
    key=tuple(coord)
    assert key not in seen and answer(key)==b and classes(r,g)>1
    seen.add(key)
    i,=[j for j in S if key in lists[j]]
    r=step(r,i,b)
    assert r[ref[0]]>0
   assert classes(r,g)==1 and ad<=best
   for tie in ['index','coordinate']:
    q=simulate(s,g,lists,answer,tie,ref[0])
    if tie=='index':assert q<=gr
    assert q<=grw
    v[tie+'_observed']+=q
    v[tie+'_fewer']+=q<ad
    v[tie+'_more']+=q>ad
    v[tie+'_same']+=q==ad
   d=dict(zip(cols,[ad,actual,blocks(reversed(S)),rr,blocks(sorted(S,key=lambda i:z[i])),blocks(sorted(S,key=lambda i:-z[i])),min(all_orders),max(all_orders),statistics.mean(all_orders)]))
   v.update(d);rosters[(target,a)].update(d)

assert (working['cases'],working['initial'],working['ambiguous'])==(887,14780587,459)
print(working)
for k,v in buckets.items():print(k,dict(v))
for tgt in ['panel','pooled']:
 print(tgt,'totals', [(i,round(sum(v[i] for (x,b),v in buckets.items() if x==tgt),3))for i in cols])
 print('per-roster prefix minus adaptive', [rosters[tgt,a]['prefix']-rosters[tgt,a]['adaptive']for a in range(16)])
 print('per-roster mean permutation minus adaptive', [round(rosters[tgt,a]['uniform']-rosters[tgt,a]['adaptive'],2)for a in range(16)])
# Beyond the large gait data, test for separation in the small stress cohorts.
for k,h in json.loads(Path('small/Seal.json').read_bytes()).items():assert hashlib.sha256((Path('small')/k).read_bytes()).hexdigest()==h
with open('small/Trials.csv',newline='')as f:trials=list(csv.DictReader(f))
for tag in ['walk8','eye8','eye22']:
 cases=json.loads(Path('small/proof/'+tag+'.json').read_bytes())
 logs=[r for r in trials if r['tag']+r['q']==tag]
 assert len(cases)==len(logs)
 v=Counter()
 for r,rec in zip(cases,logs):
  if len(set(r['g']))<=1:continue
  best,worst,greedy,tied,helpful=depth(tuple(r['s']),tuple(r['u']),tuple(r['g']))
  record(tag,r['s'],r['u'],r['g'],(best,worst,greedy,tied,helpful))
  assert greedy==best==int(rec['A'])
  v['disputed']+=1;v['A']+=best;v['greedy_worst']+=greedy;v['subopt_count']+=greedy>best;v['subopt_tie_count']+=tied>best
 print(tag,dict(v))
v=Counter()
with open('small/Projections.csv',newline='')as f:
 for row in csv.DictReader(f):
  if int(row['outputs'])<2:continue
  r=cases[int(row['case'])]
  best,worst,greedy,tied,helpful=depth(tuple(r['s']),tuple(r['u']),tuple(map(int,row['pattern'].split('.'))))
  sig=tuple(map(int,row['pattern'].split('.')))
  assert (greedy>best)==(int(row['double_pair'])==1)
  record('projection',r['s'],r['u'],sig,(best,worst,greedy,tied,helpful))
  assert best==int(row['A'])
  v['disputed']+=1;v['A']+=best;v['greedy_worst']+=greedy;v['subopt_count']+=greedy>best;v['subopt_tie_count']+=tied>best
print('eye22 projections',dict(v))
print('Article Table I (best, worst, greedy indexed, greedy worst tie)',depth((11,3,4,4),(11,19,18,18),(0,0,1,1)))
with open('Margin.csv',newline='')as f:
 audits=list(csv.DictReader(f))
assert len(audits)==1774
for design in ('ordinary','target'):
 for target in ('panel','pooled'):
  R=[r for r in audits if r['design']==design and r['output']==target]
  print('Allowance',design,target,len(R),sum(int(r['change'])for r in R),sum(int(r['strict'])for r in R))
for n in (43,44):
 row,=[r for r in audits if r['case']==str(n) and r['roster']=='gait00' and r['output']=='pooled']
 print('Minimum, change and reversal by 8, case',n+1,row['anchor'],row['change'],row['strict'])
 assert (row['anchor'],row['change'],row['strict'])==(('5','0','0')if n==43 else ('2','1','1'))
for k,v in summary.items(): print(k,dict(v))

