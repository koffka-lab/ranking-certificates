"""Paired persistent-error simulation by independent regular streams. Faults are deterministic overrides."""
import numpy as np,sys,os,json
from pathlib import Path
sys.path.insert(0,os.getcwd())
from streams import walk,meta,sha
names=['walk','eye']
def read(p):return json.loads(Path(p).read_bytes())
def sizes(name):return [8,22]if name=='eye'else [8]
def edges(q,Q):return np.array([Q*i+j for i in range(q)for j in range(q)])
def simulate(name):
    p='input/'+name;Q=read(p+'.json')['q'];T=np.load(p+'_key.npz')['truth']
    k=int(T[0].sum());m,n=T.shape[1:]
    rng=np.random.default_rng(725436+names.index(name));g=np.random.default_rng(538319+names.index(name))
    probs=rng.uniform(.6,.9,T.shape)
    streams=[walk(probs,T,rng)[1:]for _ in range(32)]
    Y=np.stack([s[0]for s in streams]);J=np.stack([s[1]for s in streams])
    np.savez_compressed(p+'_draws.npz',yes=Y,cost=J)
    plans=[]
    for q in sizes(name):
        A=T[edges(q,Q)]
        for run in range(16 if q==22 else 32):
            for law in ['spread','one','linked','replace']:
                b=q-1;i=int(g.integers(q));L=g.permutation(q);f=[]
                if law in ('spread','one'):
                    I=g.permutation(q*q)
                    for h in range(b):
                        z=I[0]if law=='one'else I[h]
                        # One 22-view panel has only eight positive links. Cap denials there.
                        kind=h%2 if law=='spread' or h<2*k else 0
                        available=np.argwhere(A[z]==kind)
                        assert any((z,u,v)not in f for u,v in available)
                        while True:
                            u,v=g.choice(available)
                            if (z,u,v)not in f:break
                        f.append((z,u,v))
                elif law=='linked':
                    u=int(g.choice(np.flatnonzero(A[i*q].any(1))))
                    for j in L[:b]:
                        h=i*q+j;f.append((h,u,np.flatnonzero(A[h,u])[0]))
                else:
                    # Target one right view. Replace the same core token by a spare there.
                    j=int(g.integers(q));v=int(g.choice(np.flatnonzero(A[j].any(0))))
                    spare=int(g.choice(np.flatnonzero(~A[j].any(0))))
                    for i in L:
                        h=i*q+j;u=int(np.flatnonzero(A[h,:,v])[0])
                        f.append((h,u,spare))
                        if len(f)==b:break
                        f.append((h,u,v))
                        if len(f)==b:break
                assert len(set(f))==b
                plans.append(dict(q=q,run=run,law=law,force=[[int(h),int(u),int(v),int(not A[h,u,v])]for h,u,v in f]))
    Path(p+'_plans.json').write_text(json.dumps(plans))
    N=Y.size;P=k*Q*Q*32
    return dict(N=N,P=P,regular_errors=int((T!=Y).sum()),bound=(N-P)*(2/3)**59+P*(2/3)**46,max_rounds=int(J.max()))
if __name__=='__main__':
    assert all(sha(f)==h for f,h in read('Lock.json')['files'].items())
    assert (meta['yes'],meta['no'])==(59,46)
    result={n:simulate(n)for n in names};print(result)
    Path('Review.json').write_text(json.dumps(result,indent=2))
