"""Direct transcript audit without calling the proposed policies or reusing the fast scoring path."""
from pathlib import Path
import numpy as np,json,csv,sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'pair'))
from verify_pair import alternative,direct
def check():
 cases=json.loads((D/'Cases.json').read_bytes())
 overflow=json.loads((D/'Overflow.json').read_bytes())
 results=iter(csv.DictReader((D/'Decisions.csv').open()))
 totals=dict(cases=0,acquisition=0,extra=0,rows=0,polled=0,alternatives=0,tests=0,bounds=0,overflow=0)
 for i,info in enumerate(json.loads((D/'Scored.json').read_bytes())['boards']):
  with np.load(D/f'u{i:02d}.npz')as f:V,R=f['v'],f['r']
  for k,a in [('v',V),('r',R)]:assert hashlib.sha256(a.tobytes()).hexdigest()==info[k]
  k=info['k'];n=k+4;B=24*k+9;Q=130
  with np.load(D/f'logs{i:02d}.npz')as f:
   for c,lab in enumerate(('unchanged','left','right','swap')):
    get=lambda s:f[str(c)+'_'+s]
    meta=cases[4*i+c]
    assert (i,lab,B,k)==(meta['i'],meta['tag'],meta['B'],meta['k'])
    base=get('base');pairs=get('pairs')
    assert list(base[:,0])==sorted(base[:,0])
    alt=alternative(base.tolist(),n)
    key=alt.index(tuple(sorted(zip(*V[[0,8],:k]))))
    assert key==meta['key']and (key==0)==(c==0)
    A=np.array(alt)
    H,G=direct(R,V,A)
    target=np.column_stack((H.reshape(len(H),-1),G))
    cross=get('cross');inside=get('inside');sides=V.argsort(1)
    assert len(cross)==len(np.unique(cross[:,:3],axis=0))==meta['C']
    assert len(inside)==len(np.unique(inside[:,:4],axis=0))==B
    u,a,v,b,y=inside.T
    assert np.array_equal((sides[u,a]==sides[v,b])&(u//8==v//8),y)
    dense=np.zeros((len(A),n,n),bool)
    dense[np.arange(len(A))[:,None],A[:,:,0],A[:,:,1]]=1
    e,h,j,y=cross.T
    assert ((dense[0,V[0,sides[e//8,h]],V[8,sides[8+e%8,j]]])!=y).sum()<=7
    assert len(pairs)==len(set(map(tuple,pairs)))==9*k+k*(k-1)
    C=dense[:,pairs[:,0],pairs[:,1]]
    diff=C!=C[0]
    assert diff.sum()==(dense!=dense[0]).sum()
    assert np.array_equal(C[0],np.arange(len(pairs))<k)
    # Check the necessary witnesses and all directed separations at the tight fixed length.
    for x in range(k):
     ix=np.where(diff[:,x]&(diff[:,:k].sum(1)==1))[0]
     assert len(ix)==8 and len(set(H[t].tobytes() for t in ix))>=2
     assert (diff[ix].sum(1)==2).all()
     totals['bounds']+=1
    weights=np.r_[np.full(9*k,15),np.zeros(len(pairs)-9*k)]
    distances=(diff*weights)@np.logical_not(diff).T
    labels=np.array([z.tobytes()for z in H],dtype='V1280')
    assert (distances[1:][labels[1:,None]!=labels[None,:]]>=15).all()
    if c==0:
     ex=overflow[i];idx=ex['wrongSpare']
     alive=8*~diff[:,idx].astype(bool)<=7
     assert alive.sum()==1 and np.flatnonzero(alive)[0]==ex['rival'] and (H[alive][0]!=H[0]).any()
     totals['overflow']+=1
    flip=get('flip');order=get('order');pan=get('mask')
    assert np.all(flip.sum((1,2))==7)and np.all(np.sort(order)==np.arange(64))and sorted(pan)==list(range(64))
    # Reconstruct responses on each logged physical question, directly list the permitted histories.
    kinds={}
    for name in ['original','fixed','split','locate']:
     log=get(name);assert log.shape==(Q,B,3)
     t,z,d=log.astype('i4').transpose(2,0,1)
     assert (np.diff(np.sort(64*t+z,axis=1),axis=1)>0).all()
     j=np.arange(Q)[:,None]
     seen=np.where(pan[z]<j%65,C[0,t],C[key,t])^flip[j//65,t,z]
     assert np.array_equal(seen!=C[0,t],d)
     miss=np.empty((Q,len(A)),bool);fresh=np.empty_like(miss)
     # Here a response is possible whenever either of the two histories supplies it.
     for start in range(0,Q,13):
      sl=slice(start,start+13)
      wrong=seen[sl,None,:]!=C[:,t[sl]].transpose(1,0,2)
      miss[sl]=(wrong & (seen[sl,None,:]!=C[0,t[sl]][:,None,:])).sum(2)<=7
      fresh[sl]=wrong.sum(2)<=7
     assert miss[:,key].all()and miss[[64,129]].all()
     kinds[name]=miss
     if name=='locate':
      kinds['trust']=fresh
      if c:
       assert (miss[[0,65]].sum(1)==1).all()
       for q in [0,65]:
        stop=meta['adaptive']
        cost=((C[:,t[q,:stop]]!=seen[q,:stop])&d[q,:stop].astype(bool)).sum(1)
        assert np.flatnonzero(cost<=7).tolist()==[key]
     totals['polled']+=Q*B
    kinds['envelope']=np.ones_like(miss)
    x,y=A.astype('i8').transpose(2,0,1)+1
    pre=np.stack([((x**p*y).sum(1)%31)for p in (1,2,3)],1)
    kinds['late']=np.broadcast_to((pre==pre[0]).all(1),miss.shape)
    cache={}
    for name in ['late','envelope','original','fixed','split','locate','trust']:
     for j,alive in enumerate(kinds[name]):
      row=next(results);assert (int(row['roster']),row['tag'],row['policy'],int(row['stress']),int(row['copy']),int(row['paid']),row['kind'])==(i,lab,name,j//65,j%65,len(cross)+B,info['kind'])
      keymask=alive.tobytes()
      if keymask not in cache:
       ok=np.zeros(1290,bool);bad=ok.copy()
       if alive.any():
        w=target[alive];ok=(w==w[0]).all(0);bad=ok&(w[0]!=target[key])
       cache[keymask]=[alive.sum(),ok[:-10].all(),ok[:-10].all()and bad[:-10].any(),ok[-10:].all(),ok[-10:].all()and bad[-10:].any(),ok[:-10].sum(),bad[:-10].sum(),ok[-10:].sum(),bad[-10:].sum()]
      assert list(map(int,cache[keymask]))==[int(row[q])for q in 'live joint wrong pooled poolWrong panelSigns signWrong poolSigns psWrong'.split()]
      totals['rows']+=1
    totals['cases']+=1;totals['acquisition']+=len(cross);totals['extra']+=B
    totals['alternatives']+=len(A);totals['tests']+=Q
  if i%5==0:print('checked roster',i,flush=True)
 assert next(results,None)is None
 print(totals,flush=True)
 return totals
if __name__=='__main__':
 t=check();p=D/'Checked.json'
 if '--record'in sys.argv:p.write_text(json.dumps(t,indent=2))
 else:assert t==json.loads(p.read_bytes())
