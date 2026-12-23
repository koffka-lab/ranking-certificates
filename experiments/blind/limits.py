"""Exploratory matched-budget checks. Contaminate a whole link, then cross the error allowance by one."""
from pathlib import Path
import numpy as np,sys,json,collections
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'pair')]
import policy,rule
from verify_pair import alternative,direct
def check():
 summ=collections.Counter()
 for i,info in enumerate(json.loads((D/'Scored.json').read_bytes())['boards']):
  with np.load(D/f'u{i:02d}.npz')as f:V,R=f['v'],f['r']
  k=info['k'];n=k+4;B=24*k+9
  with np.load(D/f'logs{i:02d}.npz')as f:
   for c in [1,2,3]:
    get=lambda s:f[str(c)+'_'+s]
    m=get('base');ordered=get('order')
    alt=alternative(m.tolist(),n)
    A=np.array(alt);H,G=direct(R,V,A)
    key=alt.index(tuple(sorted(zip(*V[[0,8],:k]))))
    pairs,delta=policy.render_edges(m,A,n)
    assert np.array_equal(pairs,get('pairs'))
    # Each combination of whole-link copies on every changed edge.
    cols=np.flatnonzero(delta[:,key]);Q=2**len(cols)
    bits=(np.arange(Q)[:,None]>>np.arange(len(cols)))&1
    discord=np.zeros((Q,len(delta)),bool);discord[:,cols]=bits
    f0=get('flip')[0]
    def read(col,j):
     p=ordered[col,j]
     return discord[np.arange(Q),col]^f0[col,p],p
    log,alive,forced=policy.schedule(k,Q,delta,read,'locate')
    assert alive[:,key].all()
    safe=policy.outputs(alive,H,G);naive=policy.outputs(forced,H,G)
    gold=np.r_[H[key].ravel(),G[key]]
    assert ((safe==gold)|(safe==2)).all()
    for name,result in [('protected',safe),('trust',naive)]:
     report=(result[:,:1280]!=2).all(1);wrong=(result[:,:1280]!=gold[:1280]).any(1)
     summ[name+'Issued']+=int(report.sum());summ[name+'False']+=int((report&wrong).sum())
    summ['patterns']+=Q
    if c==3:continue
    # Real change is a single replacement. Preserve only the missing-original
    # disagreement, copy intake elsewhere. Insert seven or eight erroneous
    # denials at another original, making a swap look possible.
    actual=np.flatnonzero(delta[:k,key])[0]
    other=next(j for j in range(k)if j!=actual)
    def adversary(col,j):
     return (col==actual)|((col==other)&(j<np.array([7,8]))),ordered[col,j]
    log,ok,_=policy.schedule(k,2,delta,adversary,'locate')
    assert ok[0,key] and not ok[1,key]
    for row in [0,1]:
     idx=np.flatnonzero(ok[row]);answer=H[idx]
     assert len(log[row])==B and len(answer)>0
     wrong=np.all(answer==answer[0])and np.any(answer[0]!=H[key])
     summ['overflow'+str(row+7)]+=int(wrong)
    summ['replacementControls']+=1
 return dict(summ)
if __name__=='__main__':
 z=check();f=D/'Limits.json';print(z)
 if '--record'in sys.argv:f.write_text(json.dumps(z,indent=2))
 else:assert json.loads(f.read_bytes())==z
