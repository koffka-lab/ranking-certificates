"""Transcript-only path reconstruction. Independent of the search implementation and Theorem 20 list claims."""
from pathlib import Path
import json,itertools,csv
from collections import Counter
import numpy as np
def get(p):return json.loads(Path(p).read_bytes())
def infer(K,B,q):
    # If k were different, a size t maximal matching costs at least |k-t|.
    sizes=[]
    for e in list(range(q))+list(range(q,q*q,q)):
        u,v=np.nonzero(K[e]&B[e])
        assert len(set(u))==len(set(v))==len(u)
        x=np.setdiff1d(np.arange(K.shape[1]),u);y=np.setdiff1d(np.arange(K.shape[2]),v)
        assert K[e][np.ix_(x,y)].all()
        sizes.append(len(u))
    allowed=[a for a in range(1,min(K.shape[1:])+1) if sum(abs(a-t) for t in sizes)<q]
    assert len(allowed)==1
    return allowed[0]
def search(X,Y,k,q):
    rv=[];seen=[];invert=[]
    for i in range(q*q):
        u,v=np.where(X[i]&Y[i]);seen.append(len(u))
        good=len(set(u))==len(set(v))==len(u)
        if good and len(u)<k:
            a=np.setdiff1d(np.arange(X.shape[1]),u);b=np.setdiff1d(np.arange(X.shape[2]),v)
            assert X[i][np.ix_(a,b)].all()
        rv.append(dict(zip(u.tolist(),v.tolist()))if good and len(u)==k else {})
        invert.append(dict(zip(v.tolist(),u.tolist()))if rv[-1] else {})
    # Any feasible target has a disagreement-free path among q edge-disjoint paths.
    # Generate the full per-panel domain, then enforce consistency and exact paid costs.
    domains=[]
    for i,j in itertools.product(range(q),repeat=2):
        g=i*q+j
        paths=set()
        if rv[g]:paths.add(tuple(sorted(rv[g].items())))
        for a,b in zip([a for a in range(q)if a!=i],[b for b in range(q)if b!=j]):
            F,G,H=rv[i*q+b],invert[a*q+b],rv[a*q+j]
            if not F or not G or not H:continue
            w=tuple(sorted((s,H[G[t]])for s,t in F.items()if t in G and G[t]in H))
            if len(w)==k:paths.add(w)
        dom=[]
        for h in paths:
            u,v=np.array(h).T
            inc=seen[g]+int(X[g,u,v].sum())-2*int((X[g,u,v]&Y[g,u,v]).sum())
            if inc<q:dom.append((dict(h),set(v),inc))
        assert dom
        domains.append(dom)
    # Recursively impose four-cycles on a row-major traversal. Prune only by paid counts.
    rem=np.cumsum([0]+[min(m[2]for m in a)for a in domains[::-1]])[::-1]
    result={};stack=[]
    def visit(g,c):
        if c+rem[g]>=q:return
        if g==q*q:
            out=np.empty((2*q,k),'u1')
            out[0]=sorted(stack[0][0])
            for j in range(q):out[q+j]=[stack[j][0][x]for x in out[0]]
            for i in range(1,q):
                inv={v:u for u,v in stack[i*q][0].items()};out[i]=[inv[v]for v in out[q]]
            result[out.tobytes().hex()]=int(c)
            return
        i,j=divmod(g,q)
        for z in domains[g]:
            h,b,r=z
            if j and h.keys()!=stack[i*q][0].keys():continue
            if i and b!=stack[j][1]:continue
            if i and j:
                h0=stack[i*q][0];a=stack[0][0];d=stack[j][0]
                if {(h0[x],h[x])for x in h}!={(a[x],d[x])for x in a}:continue
            stack.append(z);visit(g+1,c+r);stack.pop()
    visit(0,0)
    assert result
    return result
def bound(W,q,k):
    assert len(W)<=q and sum(q-c for c in W.values())<=q
    if len(W)==1:return
    maps=[]
    for key in W:
        U=np.frombuffer(bytes.fromhex(key),'u1').reshape(2*q,k)
        maps.append(U)
    # Match token names using a common view other than the potentially varying one.
    fixed=[i for i in range(2*q)if len({tuple(sorted(V[i]))for V in maps})==1]
    assert len(fixed)==2*q-1
    Z=np.stack([V[:,V[fixed[0]].argsort()]for V in maps])
    assert np.any(Z!=Z[0],axis=0).sum()==1
def board(hexkey,q,k,shape):
    M=np.zeros(shape,bool);V=np.frombuffer(bytes.fromhex(hexkey),'u1').reshape(2*q,k)
    for i,j in itertools.product(range(q),repeat=2):M[i*q+j,V[i],V[q+j]]=True
    return M
def signs(T,N):
    H=np.array([A[np.arange(len(A)),N[z][d]].sum(1)for z,M in enumerate(T)for d,A in enumerate([M,M.T])])
    i,j=np.triu_indices(5,1)
    return np.sign(H[:,i]-H[:,j]).ravel()
def check(tag,rows):
    stats=Counter();p='input/'+tag
    Q=get(p+'.json')['qmax'];J=get(p+'_plans.json')
    T0=np.load(p+'_key.npz')['truth']
    with np.load(p+'_draws.npz')as z:cost=z['cost'];ans=z['yes']
    with np.load(p+'_ranks.npz')as z:
        C={}
        for key in z.files:
            r=z[key]
            assert (np.sort(r,axis=2)==np.arange(1,r.shape[2]+1)).all()
            C[key]=np.nonzero(r==1)[2].reshape(5,-1)
    for q in sorted({a['q'] for a in J}):
        ab=list(itertools.product(range(q),repeat=2));idx=[Q*i+j for i,j in ab]
        N=[[C[f'{i}{j}{d}'] for d in (0,1)]for i,j in ab]
        T=T0[idx];target=signs(T,N)
        p0='proof/'+tag+str(q)
        traces=get(p0+'.json')
        with np.load(p0+'.npz')as z:masks=z['initial'];outputs=z['orders']
        for ix,a in enumerate(r for r in J if r['q']==q):
            r=a['run'];Y=ans[r,idx].copy();S=cost[r,idx].copy()
            for e,u,v,z in a['force']:
                assert z!=T[e,u,v]
                Y[e,u,v]=z;S[e,u,v]=59 if z else 46
            assert int((T!=Y).sum())==q-1
            for j,typ in enumerate(['blind','known','dense']):
                h=ix*3+j;tr=traces[h];K=np.unpackbits(masks[h])[:T.size].reshape(T.shape).astype(bool)
                if j==0:k=infer(K,Y,q)
                assert k==int(T[0].sum())
                W=search(K,Y,k,q)
                assert W==tr['W']
                bound(W,q,k)
                stats['unique_lists']+=1;stats['multi']+=int(len(W)>1)
                data=[(board(w,q,k,T.shape),c)for w,c in W.items()]
                assert any(np.array_equal(M,T)for M,c in data)
                for M,c in data:assert ((Y!=M)&K).sum()==c
                for name,shift in ([('blind',0),('batch',1)]if not j else [(typ,j+1)]):
                    row=rows[tag,q,a['law'],r,name]
                    out=outputs[ix*4+shift]
                    assert np.array_equal(out,target)
                    seq=tr['batch'if name=='batch'else 'adaptive']
                    if name!='batch':assert len(seq)<=q-1
                    if name=='batch':
                        for (M,c),(U,d) in itertools.combinations(data,2):
                            if not np.array_equal(signs(U,N),signs(M,N)):
                                dist=sum(M[e,x,y]!=U[e,x,y]for e,x,y,_ in seq)
                                assert dist>2*(q-1)-c-d
                        if q<=5:assert len(seq)<=q-1
                    paid=K.copy()
                    for e,u,v,bit in seq:
                        assert not paid[e,u,v]and Y[e,u,v]==bit
                        paid[e,u,v]=True
                    assert int(paid.sum())==int(row['pairs'])and 3*int(S[paid].sum())==int(row['votes'])
                    live=[M for M,c in data if ((Y!=M)&paid).sum()<q]
                    assert len(live)==int(row['left'])and all(np.array_equal(out,signs(M,N))for M in live)
                    stats['transcripts']+=1;stats['orders']+=len(out)//10;stats['signs']+=len(out)
    print(tag,dict(stats),flush=True)
    return dict(stats)
if __name__=='__main__':
    rows={(r['tag'],int(r['q']),r['law'],int(r['run']),r['method']):r for r in csv.DictReader(open('Trials.csv'))}
    out={n:check(n,rows)for n in ['main','comp','other','all']}
    Path('Independent.json').write_text(json.dumps(out,indent=2))
