"""Different verification of the one-unit stress test. Original answer key used as a check only.
Recompute every competing double move at the reference which passes a panel-count condition.
Unit tests for the smaller design use brute force and no move assumptions.
"""
from pathlib import Path
import csv,json,collections,itertools
import numpy as np
root=Path(__file__).resolve().parent/'large'
def rows(f):return list(csv.DictReader(open(f)))
def read(f):return json.loads((root/f).read_bytes())
def check():
    z=rows("Margin.csv")
    aux=rows('Sensitivity.csv')
    assert len(z)==len(aux)==1774
    assert all((r['change'],r['strict'])==(u['extra'],u['strict']) for r,u in zip(z,aux))
    for n in ('directions','reversals','samePool','sameRev'):
        assert all(r[n]==u[n] for r,u in zip(z,aux)),n
    totals=collections.Counter()
    for a in range(16):
        tag='gait%02d'%a
        w=read(f'proof/{tag}.json')
        jobs=read(f'input/{tag}_plans.json')['jobs']
        T=np.load(root/f'input/{tag}_key.npz')['truth'].astype(bool)
        k=int(T[0].sum())
        with np.load(root/f'input/{tag}_ranks.npz') as obj:
            F=obj['left'].argmin(3);B=obj['right'].argmin(3)
        left,right=np.where(T[0])
        U=np.stack([T[8*h][:,right].argmax(0)for h in range(8)])
        V=np.stack([T[h][left].argmax(1)for h in range(8)])
        assert T[np.arange(64).reshape(8,8,1),U[:,None],V[None,:]].all()
        K=np.load(root/f'proof/{tag}.npz')['mask']
        def hits(X,Y):
            e=np.arange(64)[:,None]
            x=np.repeat(X,8,axis=0);y=np.tile(Y,(8,1))
            R=(F[e,:,x]==y[:,:,None]).sum(1);L=(B[e,:,y]==x[:,:,None]).sum(1)
            return np.stack([R,L],1)
        H=hits(U,V)
        for ix,(r,j) in enumerate(zip(w,jobs,strict=True)):
            Y=T.copy()
            for e,x,y,b in j['force']:Y[e,x,y]=b
            start=np.unpackbits(K[ix])[:T.size].reshape(T.shape).astype(bool)
            accepted=(Y&start).sum((1,2))
            cross=np.arange(64)%8==0;cross[:8]=True
            lb=min(np.where(cross,abs(accepted-t),np.maximum(accepted-t,0)).sum()for t in range(1,min(T.shape[1:])) if t!=k)
            assert lb>8
            for mode in ('panel','pooled'):
                totals['checked']+=1
                paid=start.copy()
                for e,x,y,b in r[mode]['adaptive']:paid[e,x,y]=True
                bad=((T!=Y)&paid).sum((1,2))
                if bad.sum()<7 or max(bad)>1:continue
                assert bad.sum()==7
                totals['eligible']+=1
                for l,d in np.ndindex(8,8):
                    mask=np.zeros((8,8),bool);mask[l]=1;mask[:,d]=1
                    if bad[~mask.ravel()].any():continue
                    totals['pairs']+=1
                    aa=np.flatnonzero(~T[8*l].any(1));bb=np.flatnonzero(~T[d].any(0))
                    valid=np.ones((k,len(aa),len(bb)),bool)
                    for x,y in zip(*np.where(mask)):
                        h=8*x+y
                        # On each changed panel directly count disagreements left after
                        # clearing the old cell and setting the new one.
                        o=U[x,:,None,None];p=V[y,:,None,None]
                        i=aa[None,:,None]if x==l else o
                        v=bb[None,None,:]if y==d else p
                        c=bad[h]+paid[h,o,p]*(2*Y[h,o,p]-1)+paid[h,i,v]*(1-2*Y[h,i,v])
                        valid&=c+bad[h]==1
                        if not valid.any():break
                    totals['considered']+=valid.size
                    for p,u,v in zip(*np.where(valid)):
                        totals['feasible']+=1
                        X=U.copy();G=V.copy()
                        X[l,p]=aa[u];G[d,p]=bb[v]
                        cand=hits(X,G)
                        mat=np.zeros_like(T)
                        mat[np.arange(64).reshape(8,8,1),X[:,None,:],G[None,:,:]]=1
                        assert ((mat!=Y)&paid).sum()==8
                        base=H
                        if mode=='pooled':base=H.sum((0,1));cand=cand.sum((0,1))
                        if not np.array_equal(base[...,None,:]>=base[...,None],cand[...,None,:]>=cand[...,None]):
                            totals['changed']+=1
    totals['changed']+=0
    assert not totals['changed']
    Path('SecondCheck.json').write_text(json.dumps(dict(totals),indent=2))
    print(totals)
if __name__=='__main__':check()
