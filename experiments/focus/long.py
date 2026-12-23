"""Exploratory union guard. Does not change policy or primary estimates."""
from pathlib import Path
import numpy as np,sys,json,collections
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'blind'),str(D.parent/'pair')]
import seek,policy,rule
from verify_pair import direct,alternative
def count(C,log,k,h,key):
 q=len(log);col,_,d=log.astype('i4').transpose(2,0,1);p=len(C)
 cnt=np.bincount((np.arange(q)[:,None]*p+col).ravel(),weights=d.ravel(),minlength=p*q).reshape(q,p)
 cost=cnt@(~C).astype(float)
 orig=(cnt[:,:k]>0).astype(float)@(~C[:k]).astype(float)
 private=cnt[:,k:]@(~C[k:]).astype(float)
 union=(cost<=7)|((orig<=1)&(private==0))
 # Independent check by finding the best single original to exempt.
 waived=np.maximum.reduce([cnt[:,i,None]*(~C[i])[None,:]for i in range(k)])
 assert np.array_equal(union,(cost<=7)|(cost==waived))
 assert union[:,key].all()
 def test(live):
  one=h[live.argmax(1)]
  full=live.any(1)&~(live&(h[None,:]!=one[:,None])).any(1)
  return full& (one==h[key]),full&(one!=h[key])
 a,b=test(cost<=7);c,e=test(union)
 assert not e.any()
 return np.stack([np.ones(q,int),a,b,c,e],1)
def run():
 out=collections.defaultdict(lambda:np.zeros(5,'i8'))
 for i in range(11):
  with np.load(D/f'u{i:02d}.npz')as f:V,R=f['v'],f['r']
  cases=json.loads((D/f'case{i:02d}.json').read_bytes())
  with np.load(D/f'log{i:02d}.npz')as f:
   for l,rec in enumerate(cases):
    rep,c=divmod(l,4);tag='altered' if c else 'control'
    get=lambda s:f[f'{rep}_{c}_{s}'];k=rec['k'];m=get('base').astype(int);key=rec['key']
    A=rule.candidates(m,k+4)
    pairs,C=policy.render_edges(m,A,k+4)
    seq=alternative(m.tolist(),k+4)
    H,_=direct(R,V,np.asarray(seq))
    labels={s:a.tobytes()for s,a in zip(seq,H)}
    h=np.array([labels[tuple(sorted(map(tuple,a)))]for a in A],dtype='V1280')
    assert np.array_equal(pairs,get('pairs'))
    order=get('order');pan=get('panel');e=np.flatnonzero(~C[:k,key])[0]
    # Include the primary transcript, plus all run lengths from 0 through 64
    # on a retained original and copy levels 0, 32 and 64.
    cuts=np.repeat([0,32,64],65);length=np.tile(np.arange(65),3)
    def read(x,j):
     z=order[x,j];return ((pan[z]>=cuts)&C[x,key])^((x==e)&(j<length)),z
    for name in ['burst','split']:
     old=get(name)
     for law,z in [('early',old[:65]),('scattered',old[65:130])]:
      out[law+'_'+tag+'_'+name]+=count(C,z,k,h,key).sum(0)
     log=seek.choose(k,len(cuts),C,read,name)[0]if name=='burst'else policy.schedule(k,len(cuts),C,read,name)[0]
     assert np.array_equal(log[[7,72,137]],old[[0,32,64]])
     results=count(C,log,k,h,key)
     for cut in [0,32,64]:
      out[str(cut)+'_'+tag+'_'+name]+=results[cuts==cut].sum(0)
     out['long_'+tag+'_'+name]+=results[length>7].sum(0)
  if i%3==0:print('checked',i,flush=True)
 return {k:v.tolist() for k,v in out.items()}
if __name__=='__main__':
 z=run();p=D/'Long.json'
 if '--record'in sys.argv:p.write_text(json.dumps(z,indent=2))
 else:assert z==json.loads(p.read_bytes())
 print({k:v for k,v in z.items()if 'altered' in k})
