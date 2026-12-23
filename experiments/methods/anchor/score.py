import numpy as np
def reciprocal(G):
    # Zhong et al. Pairwise distance on the union, per-row normalization.
    d=np.maximum(0.,2-2*G);np.fill_diagonal(d,0)
    d/=np.maximum(d.max(1,keepdims=True),1e-15)
    p=np.argsort(d,axis=1,kind='stable')
    n=len(p);k=min(n-1,20)
    def neighbors(k):
        m=np.zeros_like(G,bool);np.put_along_axis(m,p[:,:k+1],True,axis=1)
        return [set(np.where(q)[0]) for q in m&m.T]
    large=neighbors(k);small=neighbors(int(np.rint(k/2)))
    v=np.zeros_like(d)
    for i,l in enumerate(large):
        u=set(l)
        for j in l:
            t=small[j]
            if 3*len(l&t)>2*len(t):u.update(t)
        cols=sorted(u);v[i,cols]=np.exp(-d[i,cols]);v[i]/=v[i].sum()
    v=np.mean(v[p[:,:min(6,n)]],axis=1)
    w=np.zeros_like(d)
    for row in v.T:
        idx=np.flatnonzero(row)
        w[np.ix_(idx,idx)]+=np.minimum.outer(row[idx],row[idx])
    return .7*w/(2-w)-.3*d
names=['Cos','Snorm','CSLS','Dual','Krec']
def matrices(G,cut):
    s=G[:cut,cut:]
    def z(a):return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-15)
    def c(a):return np.sort(a,axis=1)[:,-10:].mean(1,keepdims=True)
    def logz(a):return np.log(np.exp(a/.1).sum(1,keepdims=True))
    r=reciprocal(G)
    for x,d in [(s,r[:cut,cut:]),(s.T,r[cut:,:cut])]:
        yield [x,(z(x)+z(x.T).T)/2,2*x-c(x)-c(x.T).T,2*x/.1-logz(x)-logz(x.T).T,d]
