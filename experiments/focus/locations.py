"""Post hoc location sensitivity. Harvest the entire set of retained originals."""
import sys,numpy as np,json,collections
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'blind'),str(D.parent/'pair')]
import seek,policy,rule
from verify_pair import alternative,direct
def run(start=0,step=1):
 out=collections.defaultdict(lambda:np.zeros(8,'i8'))
 for i in range(start,11,step):
  with np.load(D/f'u{i:02d}.npz')as f:V,R=f['v'],f['r']
  cases=json.loads((D/f'case{i:02d}.json').read_bytes())
  with np.load(D/f'log{i:02d}.npz')as f:
   for l,rec in enumerate(cases):
    rep,c=divmod(l,4);tag=['control','left','right','swap'][c]
    get=lambda s:f[f'{rep}_{c}_{s}'];k=rec['k'];m=get('base').astype(int);key=rec['key']
    A=rule.candidates(m,k+4)
    pairs,C=policy.render_edges(m,A,k+4)
    seq=alternative(m.tolist(),k+4)
    H,_=direct(R,V,np.asarray(seq))
    labels={s:a.tobytes()for s,a in zip(seq,H)}
    h=np.array([labels[tuple(sorted(map(tuple,a)))]for a in A],dtype='V1280')
    assert np.array_equal(pairs,get('pairs'))
    order=get('order');pan=get('panel');e=np.flatnonzero(~C[:k,key])
    cuts=np.tile(np.arange(65),len(e));err=np.repeat(e,65);q=len(cuts)
    def read(x,j):
     z=order[x,j];return ((pan[z]>=cuts)&C[x,key])^((x==err)&(j<7)),z
    for name in ['burst','split','splitChase']:
     log,ok=(policy.schedule if name=='split'else seek.choose)(k,q,C,read,name)[:2]
     assert np.array_equal(log[:65],get(name)[:65]) and ok[:,key].all()
     col,panel,d=log.astype('i4').transpose(2,0,1)
     assert (np.diff(np.sort(col*64+panel,axis=1),axis=1)>0).all()
     cnt=np.bincount((np.arange(q)[:,None]*len(pairs)+col).ravel(),weights=d.ravel(),minlength=len(pairs)*q).reshape(q,-1)
     assert np.array_equal(ok,cnt@(~C).astype(float)<=7)
     same=h==h[key]
     full=~ok[:,~same].any(1)
     assert (ok&~same).any(1)[~full].all()
     z=full.reshape(-1,65)
     out[tag+'_'+name]+=[q,full.sum(),65,z.all(0).sum(),z.any(0).sum(),len(z),z[:,32].sum(),int(z[:,32].all())]
  if i%3==0:print('location check',i,flush=True)
 return {k:v.tolist()for k,v in out.items()}
if __name__=='__main__':
 p=D/'Locations.json'
 if '--parallel' in sys.argv:
  import concurrent.futures
  with concurrent.futures.ProcessPoolExecutor(max_workers=4)as pool:
   lists=list(pool.map(run,range(4),[4]*4))
  z={k:np.asarray([v[k]for v in lists]).sum(0).tolist()for k in lists[0]}
 else:z=run()
 if '--record'in sys.argv:p.write_text(json.dumps(z,indent=2))
 else:assert z==json.loads(p.read_bytes())
 print(z,flush=True)
