from pathlib import Path
import itertools,hashlib,io,json,zipfile,sys
import numpy as np
# Read only the existing frozen verification archive. No new fits or simulated answers.
assert __debug__
D=Path(__file__).resolve().parent
digests=json.loads((D/'InputHashes.json').read_bytes())
def read(k):
 path='holdout/'+k+'.npz'
 b=(D.parent/path).read_bytes()
 assert hashlib.sha256(b).hexdigest()==digests[path]
 with np.load(io.BytesIO(b),allow_pickle=False)as f:return dict(f)
r=read('board0')
V=r['v'].astype(int)
R=(r['r']==1).astype(int)
a,b=np.triu_indices(5,1)
# Rank-one credit of each potential study link, indexed by the local slot numbers of views 0 and 8.
weights=np.zeros((11,11,128,5),int)
for i,j in itertools.product(range(8),repeat=2):
 p=8*i+j
 l=V[i,V[0].argsort()]
 h=V[8+j,V[8].argsort()]
 weights[:,:,2*p]=R[0,p].transpose(1,2,0)[l[:,None],h]
 weights[:,:,2*p+1]=R[1,p].transpose(2,1,0)[l[:,None],h]
truth=set(zip(V[0,:7],V[8,:7]))
def account(mm):
 M=set(mm); choices=[M]
 for x,y in mm:
  choices.extend((M-{(x,y)})|{(u,y)}for u in sorted(set(range(11))-{e for e,_ in M}))
  choices.extend((M-{(x,y)})|{(x,u)}for u in sorted(set(range(11))-{e for _,e in M}))
 for (x,y),(u,v) in itertools.combinations(mm,2):
  choices.append((M-{(x,y),(u,v)})|{(x,v),(u,y)})
 assert len(choices)==78
 table=np.zeros((78,11,11),dtype=bool)
 for t,g in enumerate(choices):
  for x,y in g:table[t,x,y]=True
 H=np.array([sum(weights[x,y]for x,y in g)for g in choices])
 T=H.sum(1)
 def cmp(h):return np.sign(h[...,a]-h[...,b])
 orders=cmp(H).reshape(78,-1)
 pool=cmp(T)
 top=T==T.max(1,keepdims=True)
 ref=choices.index(truth)
 def diff(y):return (y!=y[ref]).any(1)
 return table,ref,T[ref],diff(orders),diff(pool),diff(top),pool
cases=[];changed=[]
for sw in range(57,78):
 for seed in range(8):
  x=read(f't0_{sw:03}_{seed}');assert int(x['typ'])==3
  if seed==0:
   mm=list(map(tuple,x['m'].astype(int)))
   N,key,hits,full,pooled,leaders,rank=account(mm)
   assert hits.tolist()==[510,574,152,293,531]
   changed.append([full[0],pooled[0],leaders[0]])
  assert set(mm)==set(map(tuple,x['m'])) and N[key].sum()==7
  assert int(x['typ'])==3 and (x['flip'][0].sum()==7)
  edge=N[:,*x['pairs'].astype(int).T]
  # A dissent costs an error if the candidate agrees with the corrupted pairing on that link.
  charged=(edge==edge[0])
  decisions=[]
  for name in ('splitChase','safe'):
   log=x[name][:65].astype(int)
   assert log.shape==(65,177,3)
   # Ensure all binary answers are from distinct purchases with the archived potential outcomes.
   col,pan,bit=log.transpose(2,0,1)
   assert (np.diff(np.sort(64*col+pan,axis=1),axis=1)>0).all()
   expect=((x['panel'][pan]>=np.arange(65)[:,None])&(~charged[key,col]))^x['flip'][0,col,pan].astype(bool)
   assert np.array_equal(expect,bit)
   costs=np.zeros((65,78),int)
   for v in range(65):
    cols=log[v,log[v,:,2]==1,0]
    costs[v]=charged[:,cols].sum(1)
   ok=costs<=7
   assert ok[:,key].all()
   masks=[ok.sum(1)==1]+[~ok[:,d].any(1)for d in (full,pooled,leaders)]
   assert np.array_equal(ok.sum(1),x[name+'Stats'][:65,0])
   assert np.array_equal(masks[1],x[name+'Stats'][:65,1]==1280)
   assert np.array_equal(masks[2],x[name+'Stats'][:65,2]==10)
   decisions.append(np.stack(masks,1))
  cases.append(decisions)
d=np.array(cases).transpose(1,0,2,3).reshape(2,-1,4)
assert np.array_equal(d[:,:,0],d[:,:,1])
W=d[1]&~d[0]; L=d[0]&~d[1]
print('Roster A, early-concentration swaps. Correct paired decisions on the same 10,920 settings.')
print('Columns: assignment, all panel orders, pooled order, pooled winner set including ties')
print('Apparent changes among 21 swaps (last 3 columns only)',np.sum(changed,0))
print('Strengthened',d[0].sum(0))
print('Refinement  ',d[1].sum(0))
print('Wins        ',W.sum(0))
print('Losses      ',L.sum(0))
print('Ties        ',(d[0]==d[1]).sum(0))
print('Already resolved by strengthened on extra full-panel wins',d[0,W[:,1],:].sum(0))
print('Distinct swaps with pooled leader gain/loss',W[:,3].reshape(21,8,65).any((1,2)).sum(),L[:,3].reshape(21,8,65).any((1,2)).sum())
print('Distinct swaps with a change in leader from the apparent register AND any extra complete decision', (W[:,1].reshape(21,8,65).any((1,2))&np.array(changed)[:,2]).sum())
for j in (2,3):
 affected=np.repeat(np.array(changed)[:,j-1],8*65)
 print('Endpoint',j,'when the apparent record changes it: cases, wins, losses, baseline total, refinement total',affected.sum(),W[affected,j].sum(),L[affected,j].sum(),d[:,affected,j].sum(1))
 print('Endpoint',j,'resolved despite nonunique assignments',(d[:,:,j]&~d[:,:,0]).sum(1))
 assert np.all(d[:,:,j] | ~d[:,:,1])
 print('Wins by copied panels',np.flatnonzero(W[:,j].reshape(-1,65).any(0)))
 print('Losses by copied panels',np.flatnonzero(L[:,j].reshape(-1,65).any(0)))
assert d.sum(1).tolist()==[[9095,9095,9259,9449],[9144,9144,9286,9467]]
assert W.sum(0).tolist()==[49,49,33,24] and L.sum(0).tolist()==[0,0,6,6]
assert d[0,W[:,1],:].sum(0).tolist()==[0,0,24,37]
assert np.sum(changed,0).tolist()==[21,9,5]
assert (d[:,:,2]&~d[:,:,0]).sum(1).tolist()==[164,142]
assert (d[:,:,3]&~d[:,:,0]).sum(1).tolist()==[354,323]
for j,ex in [(2,[4680,18,0,3905,3923]),(3,[2600,11,0,2165,2176])]:
  sel=np.repeat(np.array(changed)[:,j-1],520)
  assert [sel.sum(),W[sel,j].sum(),L[sel,j].sum(),*d[:,sel,j].sum(1)]==ex
import csv
out=D/'Swaps.csv'
cols=['swap','draw','copies']+[pol+'_'+target for pol in ('split','refinement') for target in ('assignment','panel','pooled','winner')]
entries=[[i//520+1,i//65%8,i%65,*map(int,d[:,i].ravel())]for i in range(d.shape[1])]
if '--save'in sys.argv:
 with out.open('w',newline='')as f:csv.writer(f).writerows([cols]+entries)
with out.open(newline='')as f:
 rows=csv.reader(f)
 assert next(rows)==cols and [[int(s)for s in r]for r in rows]==entries
print('PASS paired decisions')
