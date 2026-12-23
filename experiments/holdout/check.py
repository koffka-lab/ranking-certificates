"""Separate decision and payment checker. Read only ranks, slot maps and observed histories."""
import sys,numpy as np,json,collections,itertools,hashlib,csv
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'pair'))
from verify_pair import alternative,direct
methods=['splitChase','safe']
def run(out):
 for f,h in json.loads((D/'Lock.json').read_bytes()).items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
 cnt=collections.Counter();group=[];distrib=[];curves=[];summary=[];res=[]
 for j,b in enumerate(json.loads((D/'Scored.json').read_bytes())['boards']):
  with np.load(D/f'board{j}.npz')as f:V,R=f['v'],f['r']
  for x,g in [('r',R),('v',V)]:assert hashlib.sha256(g.tobytes()).hexdigest()==b[x]
  k=b['k'];n=k+4;B=24*k+9;Q=195
  assert (np.sort(R,-1)==np.arange(1,n+1)).all()and (np.sort(V)==np.arange(n)).all()
  expected=alternative(V[[0,8],:k].T.tolist(),n)
  index=set(expected);assert len(index)==len(expected)
  changed=strict=pooled=acq=0
  arr=[];switched=[];types=[]
  tasks=[(i,h)for i in range(len(index))for h in range(1 if i<=8*k else 8)]
  for r,rep in tasks:
   with np.load(D/f't{j}_{r:03d}_{rep}.npz')as f:
    m,pairs,paid,order,panel,flip=[f[z].astype(int)for z in ['m','pairs','paid','order','panel','flip']]
    kind=int(f['typ']);types.append(kind)
    A=alternative(m.tolist(),n);truth=A.index(expected[0]);assert truth==int(f['key'])
    # A spare slot's shuffled ordinal need not equal its sorted position in alternative().
    # Establish the complete operation set and also check each physical slot independently.
    if rep==0:index.remove(A[0])
    truthslots=V[[0,8],:k].copy()
    if r>0 and r<=8*k:
     side,rem=divmod(r-1,k*4);idpos,slot=divmod(rem,4)
     truthslots[side,idpos]=V[8*side,k+slot]
    elif r>8*k:
     i1,i2=list(itertools.combinations(range(k),2))[r-1-8*k]
     truthslots[1,[i1,i2]]=truthslots[1,[i2,i1]]
    assert A[0]==tuple(sorted(zip(*truthslots)))
    left0,right0=map(set,zip(*expected[0]));left,right=map(set,zip(*A[0]))
    assert kind==(0 if truth==0 else 1 if left!=left0 else 2 if right!=right0 else 3)
    feasible=np.array(A)
    F,P=direct(R,V,feasible)
    if not rep:changed+=int((F[0]!=F[truth]).any());strict+=int((F[0]*F[truth]<0).any());pooled+=int((P[0]!=P[truth]).any())
    labels=np.column_stack([F.reshape(len(A),-1),P])
    T=np.zeros((len(A),n,n),bool)
    T[np.arange(len(A))[:,None],feasible[:,:,0],feasible[:,:,1]]=True
    a,bx,v,t=paid.T
    mem=V.argsort(1)
    assert len(paid)==len(set(map(tuple,paid[:,:3])))
    ref=T[0,V[0,mem[a//8,bx]],V[8,mem[8+a%8,v]]]
    assert np.count_nonzero(ref!=t)<=7
    acq+=len(paid)
    W=T[:,pairs[:,0],pairs[:,1]]
    diff=W!=W[0];assert diff.sum()==(T!=T[0]).sum()and np.array_equal(pairs[:k],m)
    assert len(set(map(tuple,pairs)))==len(pairs)==k*(k+8)
    assert (np.sort(order)==np.arange(64)).all()and (np.sort(panel)==np.arange(64)).all()
    assert (flip.sum((1,2))==7).all()
    for h in range(3):
     u,=np.flatnonzero(flip[h].any(1));assert u<k and not diff[truth,u]
     if h<2:
      assert (flip[h,u,order[u,:7]]==1).all()
      assert (h==0)==(u==np.flatnonzero(~diff[truth,:k])[0])
    base=f['splitChase'];safe=f['safe'];differ=(base!=safe).any(2)
    t=np.where(differ.any(1),differ.argmax(1),B)
    seen=np.zeros((Q,k),bool)
    ii,tt=np.where((base[:,:,0]<k)&(base[:,:,2]==1)&(np.arange(B)[None,:]<t[:,None]))
    seen[ii,base[ii,tt,0]]=True
    assert (seen.sum(1)[t<B]>=3).all()
    assert kind==3 or not differ.any()
    if kind in (1,2):cnt['sameReplacementReadings']+=Q*B
    switched.append(t<B)
    bank={};full=[]
    for name in methods:
     log=f[name];col,pan,den=log.astype(int).transpose(2,0,1)
     assert log.shape==(Q,B,3)and (np.diff(np.sort(col*64+pan,axis=1),axis=1)>0).all()
     l=np.arange(Q)[:,None]
     resp=np.where(panel[pan]<l%65,W[0,col],W[truth,col])^flip[l//65,col,pan]
     assert np.array_equal(den,resp!=W[0,col])
     # Verify the exact order of distinct purchases per link.
     pos=np.argsort(col,axis=1,kind='stable')
     sortedcol=col[l,pos]
     starts=np.column_stack([np.ones(Q,bool),np.diff(sortedcol,axis=1)!=0])
     seq=np.arange(B)-np.maximum.accumulate(starts*np.arange(B),axis=1)
     assert np.array_equal(pan[l,pos],order[sortedcol,seq])
     weight=np.bincount((l*len(pairs)+col).ravel(),weights=den.ravel(),minlength=Q*len(pairs)).reshape(Q,-1)
     ok=(weight@(~diff).T.astype('f8'))<=7
     assert ok[:,truth].all()and ok[64::65].all()
     if not kind:assert ok.all()
     stats=[]
     for feasibleMask in ok:
      key=feasibleMask.tobytes()
      if key not in bank:
       sel=labels[feasibleMask];constant=sel.min(0)==sel.max(0)
       assert not np.any(constant&(sel[0]!=labels[truth]))
       bank[key]=[len(sel),constant[:1280].sum(),constant[1280:].sum()]
      stats.append(bank[key])
     stats=np.asarray(stats)
     assert np.array_equal(stats,f[name+'Stats'])
     full.append(stats[:,1]==1280)
     cnt['readings']+=col.size;cnt['histories']+=Q
     cnt['releasedSigns']+=int(stats[:,1:].sum());cnt['false']+=0
    arr.append(full)
   if r%50==0 and not rep:print('checked',j,r,flush=True)
  assert len(index)==0
  a=np.asarray(arr).reshape(-1,2,3,65);d=np.asarray(switched).reshape(-1,3,65)
  assert not a[0].any()and not a[:,:,:,-1].any()
  G=dict(roster=j,k=k,baseCases=len(arr),routine=acq,extra=B*len(arr),cost=acq+B*len(arr),changed=changed,strict=strict,pooled=pooled)
  group.append(G);print(G,flush=True)
  for ix,arm in enumerate(['early','relocated','scattered']):
   for ix2,tag in enumerate(['unchanged','left','right','swap','replacement','altered']):
    mask=np.isin(types,[1,2]if ix2==4 else [1,2,3]if ix2==5 else [ix2])
    z=a[mask,:,ix,:]
    tot=z.sum((0,2));dv=z[:,1].astype(int)-z[:,0].astype(int)
    row=dict(roster=j,arm=arm,case=tag,trials=len(z)*65,base=int(tot[0]),refined=int(tot[1]),pp=100*float(dv.mean()),midBase=int(z[:,0,32].sum()),midRefined=int(z[:,1,32].sum()),divergent=int(d[mask,ix,:].sum()))
    for label,X in [('case',dv),('draw',dv.sum(1)),('level',dv.sum(0))]:
     for nm,val in [('Win',X>0),('Tie',X==0),('Loss',X<0)]:row[label+nm]=int(val.sum())
    summary.append(row)
    for c in range(65):curves.append([j,arm,tag,c,int(mask.sum()),*z[:,:,c].sum(0).tolist(),int((dv[:,c]>0).sum()),int((dv[:,c]<0).sum())])
    if tag=='swap':
     by=z.reshape(-1,8,2,65)
     bit=by.sum((0,3));diff=bit[:,1]-bit[:,0]
     pair=dv.reshape(-1,8,65).sum((1,2))
     print(j,arm,tot.tolist(),[row[t]for t in ['caseWin','caseLoss','midBase','midRefined']],diff.tolist(),flush=True)
     for it,vv in enumerate(bit):distrib.append([j,arm,it,*vv.tolist(),int(diff[it])])
     row['swapWin']=int((pair>0).sum());row['swapLoss']=int((pair<0).sum());row['swapTie']=int((pair==0).sum())
     row['minSeed']=int(diff.min());row['maxSeed']=int(diff.max())
    else:
     for key in ['swapWin','swapLoss','swapTie','minSeed','maxSeed']:row[key]=''
  for t,(r,rep)in enumerate(tasks):
   for ix,arm in enumerate(['early','relocated','scattered']):
    res.append([j,r,types[t],rep,arm,*a[t,:,ix,:].sum(1).tolist()])
 def save(f,h,rr):
  with (out/f).open('w',newline='')as g:
   wr=csv.writer(g);wr.writerow(h);wr.writerows(rr)
 save('Summary.csv',list(summary[0]),[list(x.values())for x in summary])
 save('Curve.csv',['roster','arm','case','copy','trials','splitChase','refined','win','loss'],curves)
 save('ByOperation.csv',['roster','index','type','rep','arm','splitChase','refined'],res)
 save('BySeed.csv',['roster','arm','rep','splitChase','refined','net'],distrib)
 assert cnt['histories']==788*195*2
 (out/'Checked.json').write_text(json.dumps(dict(summary=cnt,groups=group),indent=2))
 print('PASS',cnt,flush=True)
if __name__=='__main__':
 import tempfile
 if '--record'in sys.argv:run(D)
 else:
  with tempfile.TemporaryDirectory(dir=D.parent)as td:
   run(Path(td))
   for name in ['Summary.csv','Curve.csv','ByOperation.csv','BySeed.csv','Checked.json']:
    assert (D/name).read_bytes()==(Path(td)/name).read_bytes()
