"""Independent re-evaluation from complete rank tensors and every purchased answer."""
import sys,json,csv,hashlib,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'pair'))
from verify_pair import alternative,direct
def run():
 total=dict(histories=0,questions=0,alternatives=0,rows=0,readings=0,wrong=0,checkedBoundary=0,strictWitnesses=0,paired=0,controls=0)
 for file,h in json.loads((D/'Locked.json').read_bytes()).items():assert hashlib.sha256((D/file).read_bytes()).hexdigest()==h
 data=json.loads((D/'Scored.json').read_bytes())['boards']
 for i,rec in enumerate(data):
  k=rec['k'];n=k+4;B=24*k+9
  with np.load(D/f'u{i:02d}.npz')as f:V,R=f['v'],f['r']
  for name,z in [('r',R),('v',V)]:assert hashlib.sha256(z.tobytes()).hexdigest()==rec[name]
  assert np.all(np.sort(R,-1)==np.arange(1,n+1))
  metadata=json.loads((D/f'case{i:02d}.json').read_bytes())
  with np.load(D/f'log{i:02d}.npz')as f,(D/f'rows{i:02d}.csv').open()as rf:
   results=iter(csv.DictReader(rf))
   for no,item in enumerate(metadata):
    rep,case=divmod(no,4);get=lambda key:f[f'{rep}_{case}_{key}']
    m=get('base');order=get('order');P=get('panel');flip=get('flip')
    pairs=get('pairs');paid=get('paid');cost=len(paid)+B;members=V.argsort(1)
    assert len(paid)==len(np.unique(paid[:,:3],axis=0))
    assert sorted(P)==list(range(64))and (np.sort(order,axis=1)==np.arange(64)).all()
    assert np.all(flip.sum((1,2))==7)
    alt=alternative(m.tolist(),n);A=np.asarray(alt);M=len(A)
    truth=alt.index(tuple(sorted(zip(*V[[0,8],:k]))))
    T=np.zeros((M,n,n),bool)
    T[np.arange(M)[:,None],A[:,:,0],A[:,:,1]]=True
    h,a,b,v=paid.T
    assert (T[0,V[0,members[h//8,a]],V[8,members[8+h%8,b]]]!=v).sum()<=7
    assert (rep,i,cost,truth,M)==(item['rep'],item['roster'],item['paid'],item['key'],item['worlds'])
    assert len(set(map(tuple,pairs)))==len(pairs)==k*(k+8)
    opp=T[:,pairs[:,0],pairs[:,1]];delta=opp!=opp[0]
    assert delta.sum()==(T!=T[0]).sum()
    H,G=direct(R,V,A)
    y=np.column_stack([H.reshape(M,1280),G])
    different=(y[:,:1280]!=y[truth,:1280]).any(1)
    assert bool(item['changed'])==bool(different[0])
    assert (case==0)==(truth==0)
    total['controls']+=int(case==0)
    wronglinks=np.flatnonzero(delta[truth,:k])
    for z in (0,1):
     err=np.flatnonzero(flip[z].any(1));assert len(err)==1 and err[0]<k and not delta[truth,err[0]]
     if not z:assert (flip[z,err[0],order[err[0],:7]]).all() and err[0]==np.flatnonzero(~delta[truth,:k])[0]
     if case:
      swaps=[np.flatnonzero(delta[:,err[0]]&delta[:,q]).item()for q in wronglinks]
      assert np.array_equal(different[swaps],item['witness'][z])
      total['strictWitnesses']+=int(different[swaps].all())
    total['questions']+=cost;total['histories']+=1;total['alternatives']+=M
    cache={};Q=260
    for policy in ('split','splitChase','locate','burst'):
     log=get(policy);assert log.shape==(Q,B,3)
     col,panel,d=log.astype('i4').transpose(2,0,1)
     assert np.min(np.diff(np.sort(col*64+panel,axis=1),axis=1))>0
     j=np.arange(Q)[:,None];mask=P[panel]<j%65
     ans=np.where(mask,opp[0,col],opp[truth,col])^flip[j//65,col,panel]
     assert np.array_equal(ans!=opp[0,col],d)
     # Counts of entries inconsistent with both intake and each candidate.
     idx=np.broadcast_to(j,col.shape)
     weights=np.bincount((idx*len(pairs)+col).ravel(),weights=d.ravel(),minlength=Q*len(pairs)).reshape(Q,-1)
     penalties=weights@(~delta.T).astype(float)
     ok=penalties<=7
     assert ok[:,truth].all() and ok[64::65].all()
     if not case:assert ok.all()
     total['readings']+=col.size
     if case:
      # Private support and the least-supported lost original for swaps.
      s=weights[:,k:]@delta[truth,k:]
      if case==3:s+=weights[:,wronglinks].min(1)
      for z in [0,1]:
       sl=slice(z*65,z*65+65)
       if all(item['witness'][z]):
        assert np.array_equal(penalties[sl][:,different].min(1),s[sl])
        total['checkedBoundary']+=65
     for t,live in enumerate(ok):
      entry=next(results);pattern,c=divmod(t,65)
      assert (int(entry['rep']),int(entry['roster']),entry['policy'],entry['tag'],int(entry['paid']),entry['regime'],int(entry['copy']))==(rep,i,policy,item['tag'],cost,('early','scattered','wrongSpare','dispersed')[pattern],c)
      name=live.tobytes()
      if name not in cache:
       selected=y[live];known=(selected.min(0)==selected.max(0))
       bad=bool(known[:1280].all()and np.any(selected[0,:1280]!=y[truth,:1280]))
       assert not (known&(selected[0]!=y[truth])).any()
       cache[name]=[live.sum(),known[:1280].all(),known[1280:].all(),known[:1280].sum(),known[1280:].sum(),bad]
      assert list(map(int,cache[name]))==[int(entry[u])for u in ['live','joint','pooled','signs','pooledSigns','false']]
      total['wrong']+=int(cache[name][-1]);total['rows']+=1
     total['paired']+=Q
   assert next(results,None)is None and len(metadata)==32
  print('verified',i,total['rows'],flush=True)
 print(total,flush=True)
 return total
if __name__=='__main__':
 z=run();p=D/'Checked.json'
 if '--record'in sys.argv:p.write_text(json.dumps(z,indent=2))
 else:assert z==json.loads(p.read_bytes())
