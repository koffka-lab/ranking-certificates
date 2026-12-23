"""Secondary q=8 sensitivity. No cell correspondence is inferred from subject labels outside the stored reference."""
import sys,os,json,hashlib,itertools,math
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
from verify import status
def evaluate(name,flip=False):
    p='input/'+name
    with np.load(p+'.npz')as z:
        T=z['truth'];N=z['nominations']
    if flip:
        for e,d,m,x,*s in json.load(open(p+'.json'))['top_ties']:N[2*e+d,m,x]=s[-1]
    k=int(T[0].sum());n=T.shape[1]
    H=[]
    for f,x in enumerate(N):
        g=T[f//2].T if f%2 else T[f//2]
        H.append(g[np.arange(n),x].sum(1))
    H=np.array(H);i,j=np.triu_indices(7,1)
    def direct(x,y):
        slope=x[:,i]-x[:,j];f=y[i]-y[j]
        return np.array([(np.sign(slope)!=np.sign(f)).any(1),(f*slope<0).any(1),
            ((x==x.max(1,keepdims=True))!=(y==y.max())).any(1)]).T
    result=np.zeros(6,int);tested=views=0;witnesses=[]
    for u,v in np.ndindex(2,8):
        I=np.arange(64).reshape(8,8)
        I=I[v]if u==0 else I[:,v]
        g=T[I[0]].T if u else T[I[0]]
        x,y=np.where(g.any(1)[:,None]&~g.any(1)[None,:])
        total=len(x);assert total==k*(n-k)
        tested+=total;views+=1
        changed=np.zeros((total,3),bool);rebuilt=np.zeros_like(changed)
        primary=np.tile(H.sum(0),(total,1));check=primary.copy()
        partners=[]
        for e in I:
            G=T[e].T if u else T[e]
            mate=G[x].argmax(1);assert G[x,mate].all()
            partners.append(mate)
            for d in (0,1):
                L=N[2*e+d];pred=H[2*e+d]
                a,b=(x,mate)if u==d else(mate,x)
                c,h=(y,mate)if u==d else(mate,y)
                new=pred-(L[:,a].T==b[:,None])+(L[:,c].T==h[:,None])
                changed|=direct(new,pred);primary+=new-pred
                # Independent reconstruction from the retained reference contributors.
                ids,refs=np.where(T[e].T if d else T[e])
                yes=(L[:,ids]==refs)
                positions=np.full(n,-1);positions[ids]=np.arange(k)
                assert np.all(positions[a]>=0)
                rem=np.zeros((k,7),'i8')
                for l in range(k):rem[l]=np.delete(yes,l,axis=1).sum(1)
                W=np.zeros((7,n,n),bool)
                W[np.arange(7)[:,None],np.arange(n),L]=True
                res=rem[positions[a]]+W[:,c,h].T
                rebuilt|=status(res,pred);check+=res-pred
                assert np.array_equal(new,res)
        assert np.array_equal(changed,rebuilt)and np.array_equal(primary,check)
        pooled=direct(primary,H.sum(0))
        assert np.array_equal(pooled,status(check,H.sum(0)))
        result+=np.concatenate([changed.sum(0),pooled.sum(0)])
        for w in range(6):
            mask=np.hstack([changed,pooled])[:,w]
            if mask.any()and w not in witnesses:
                a0=mask.argmax();copy=T.copy();mates=np.array(partners)[:,a0]
                if u:copy[I,mates,x[a0]]=0;copy[I,mates,y[a0]]=1
                else:copy[I,x[a0],mates]=0;copy[I,y[a0],mates]=1
                D=T^copy
                assert D.sum()==16 and (T&~copy).sum()==8
                z=T[D];L=(np.arange(2**16)[:,None]>>np.arange(16))&1
                cost=(L!=z).sum(1);maxd=np.maximum(cost,16-cost)
                assert maxd.min()==8 and (maxd==8).sum()==12870
                witnesses.append(w)
    out=dict(tag=name,k=k,n=n,views=views,summary=[8,tested,*result.tolist()],examples=witnesses,hits=H.sum(0).tolist(),ties=int((np.diff(np.sort(H,axis=1),axis=1)==0).any(1).sum()))
    print(out,flush=True);return out
if __name__=='__main__':
    for t in sys.argv[1:] or ['gazeeight','vreight']:
        result=evaluate(t)
        if json.load(open('input/'+t+'.json'))['top_ties']:result['reverse']=evaluate(t,True)['summary']
        Path('calc/'+t+'.eight').write_text(json.dumps(result,indent=2))
