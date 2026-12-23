"""Shared exact vote counts and paired persistent overlays. No source identifiers exported."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

from pathlib import Path
import json,numpy as np,math,hashlib,os,sys,itertools
sizes=(64,128,256);tags=[a+str(n)for n in sizes for a in 'FDH']
E=list(itertools.product(range(3),range(3,6)))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def get(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def plan():
    N=8*9*3*sum(n*n for n in sizes)
    pos=8*9*sum(n+(n-1)+n//2 for n in sizes)
    fixed=N*sum(math.comb(835,j)*3**j*2**(835-j)for j in range(418))/5**835
    half=(.05-fixed)/2
    upper,lower=[math.ceil(math.log(count/half)/math.log(1.5))for count in [N-pos,pos]]
    bound=(N-pos)*(2/3)**upper+pos*(2/3)**lower
    assert bound+fixed<=.05
    return dict(N=N,pos=pos,yes=upper,no=lower,fixed_bound=fixed,sequential_bound=bound,joint=fixed+bound)
meta=plan()
def walk(prob,T,rng):
    # Jump only as far as the closest boundary. No unseen crossing in any jump.
    p=np.where(T,prob,1-prob).ravel();upper=meta['yes'];lower=meta['no']
    cost=np.zeros(p.size,np.int32);S=cost.copy();H=cost.copy()
    live=np.arange(p.size)
    while len(live):
        x=S[live];dist=np.minimum(upper-x,lower+x)
        left=835-cost[live]
        step=np.where(left>0,np.minimum(left,dist),dist)
        y=rng.binomial(step,p[live]);x=x+2*y-step
        cost[live]+=step;S[live]=x
        H[live]+=y*(left>0)
        live=live[(x<upper)&(x>-lower)]
    H+=rng.binomial(np.maximum(0,835-cost),p).astype(np.int32)
    assert cost.max()<65535
    return H.reshape(T.shape).astype('u2'),(S>0).reshape(T.shape),cost.reshape(T.shape).astype('u2')
def faults(T,k,z,rng):
    n=T.shape[-1];b=5 if n==k else 2
    for mode in ['scatter','cluster','decoy']:
        use=[z%9]if mode=='cluster'else range(9);f=[]
        if mode=='decoy':
            i=int(rng.integers(9));a,c=np.nonzero(T[i]);x,y=rng.choice(k,2,replace=False)
            if k==n:
                f=[[i,a[x],c[x]],[i,a[y],c[y]],[i,a[x],c[y]],[i,a[y],c[x]]]
                use=[j for j in range(9)if j!=i]
            else:f=[[i,a[x],c[x]],[i,a[x],rng.choice(np.flatnonzero(~T[i].any(0)))]]
        for j in range(b-len(f)):
            while True:
                i=int(rng.choice(use))
                if j%2:
                    a,c=np.nonzero(T[i]);x=rng.integers(k);u,v=a[x],c[x]
                else:u,v=rng.integers(0,n,2)
                if T[i,u,v]==j%2 and [i,u,v]not in f:break
            f.append([i,u,v])
        assert len(f)==b
        yield dict(run=z,law=mode,faults=[[int(i),int(u),int(v),int(not T[i,u,v])]for i,u,v in f])
def produce(tag,T,p):
    idx=tags.index(tag);k=int(T[0].sum())
    rng=np.random.default_rng(160581+idx);r0=np.random.default_rng(928932+idx)
    prob=rng.uniform(.6,.9,T.shape)
    H,Y,C=[np.stack(x)for x in zip(*(walk(prob,T,rng)for _ in range(8)))]
    plans=[row for z in range(8)for row in faults(T,k,z,r0)]
    (p/'attacks.json').write_text(json.dumps(plans))
    np.savez_compressed(p/'draws.npz',fixed=H,seq=Y,cost=C)
    return dict(regular_fixed_errors=int(((H>417)!=T).sum()),regular_seq_errors=int((Y!=T).sum()),max_cost=int(C.max()),average=float(C.mean()))
def truth(tag):
    return np.unpackbits(np.load('scores/'+tag+'.npz')['truth'],axis=-1).astype(bool)
if __name__=='__main__':
    print(meta,flush=True);table={}
    assert all(sha(p)==s for p,s in get('Lock.json')['sha'].items())
    for t in tags:
        K=np.load(_directory('STREAM_KEYS')/(t+'.npy'))
        T=np.array([K[i,:,None]==K[j,None,:]for i,j in E]);p=Path('input')/t
        assert np.all(T.sum((1,2))==get(p/'stats.json')['k'])
        np.savez_compressed('scores/'+t+'.npz',truth=np.packbits(T,axis=-1))
        table[t]=produce(t,T,p)
        (p/'seal.json').write_text(json.dumps({f.name:sha(f)for f in sorted(p.iterdir())if f.name!='seal.json'},indent=2))
        print(t,table[t],flush=True)
    Path('StreamChecks.json').write_text(json.dumps(dict(**meta,checks=table),indent=2))

