"""Ranking-dependent certificate tests. Run in an isolated directory with -B -I."""
from pathlib import Path
import sys,os,time,json,hashlib,math
import numpy as np
sys.path.insert(0,os.getcwd())
import moves,minimum,extra,negative
def scenario(U,S,P,H,vals,budget):
    # Simulate an entire persistent answer board by its differences from the reference.
    n=P.shape[-1];base=minimum.facts(U,n)
    reference=set(map(int,base.ravel()))
    if budget==8:
        V=np.array([S[v,j]for v,j in enumerate(vals)],'i4')[:,None]
        Z=np.hstack([U,V])
    else:
        group,person,index=map(int,vals);Z=U.copy()
        if group<8:
            Z[group,person]=S[group,index]
        else:
            i,j=divmod(group-8,4);a,c=divmod(index,S.shape[1])
            Z[i,person]=S[i,a];Z[4+j,person]=S[4+j,c]
    assert all(len(set(r))==len(r)for r in Z)
    other=set(map(int,minimum.facts(Z,n).ravel()))
    drop=sorted(reference-other);add=sorted(other-reference)
    assert len(drop)+len(add)==2*budget
    if budget==8:assert not drop and len(add)==16
    else:assert len(drop)==len(add)==budget
    # One fixed answer per unique cell. Mixed errors when the two explanations have equal size.
    cut=(len(drop)+1)//2
    Y=reference.difference(drop[:cut]).union(add[:budget-cut])
    assert len(Y^reference)==len(Y^other)==budget
    assert math.ceil(len(reference^other)/2)==budget
    if budget!=8:assert Y-reference and reference-Y and Y-other and other-Y
    def scores(z):
        return np.array([(P[e,d][:,z[i]]==z[j]).sum(1)
                       for e in range(16)for d in (0,1)
                       for i,j in [((e//4,e%4+4)if d==0 else(e%4+4,e//4))]])
    assert np.array_equal(scores(U),H)
    after=scores(Z)
    def status(p,q):
        a,b=np.triu_indices(7,1)
        u=np.sign(p[:,a]-p[:,b]);v=np.sign(q[:,a]-q[:,b])
        return [bool((u!=v).any()),bool((u*v<0).any()),bool(((p==p.max(1,keepdims=True))!=(q==q.max(1,keepdims=True))).any())]
    events=status(H,after)+status(H.sum(0,keepdims=True),after.sum(0,keepdims=True))
    return dict(selector=[int(v)for v in vals],reply_flips=sorted(Y^reference),budget=budget,
                errors_to_both=[len(Y^reference),len(Y^other)],events=events,hits=after.sum(0).tolist())
def run(tag,use_last=False):
    name=tag+('_opposite'if use_last else '')
    start=time.time()
    with np.load('input/'+tag+'.npz')as X:
        U=X['positions'].astype('i4');P=X['last'if use_last else 'best'].astype('i4')
        ties=np.count_nonzero(X['last']!=X['best'])
    n=P.shape[-1];k=U.shape[1];s=n-k
    assert np.shape(U)==(8,k)and s==16 and P.shape==(16,2,7,n) and P.min()>=0 and P.max()<n
    S=np.array([np.setdiff1d(np.arange(n),v)for v in U])
    H,A,B=moves.primary(U,P,S)
    path='calc/'+name
    np.savez_compressed(path+'.npz',A=A,B=B)
    sha=hashlib.sha256(Path(path+'.npz').read_bytes()).hexdigest()
    nverified=moves.direct(U,P,S,H,A,B)
    assert nverified==k*(8*s+16*s*s)
    assert sha==hashlib.sha256(Path(path+'.npz').read_bytes()).hexdigest()
    summary,evidence,checked=minimum.audit(U,S,A,B)
    Path(path+'.proof').write_text(json.dumps(evidence,separators=(',',':')))
    ext=extra.additions(H,S,P)
    neg=negative.evaluate(P,H,S)
    assert [bool(v['upper']) for v in neg]==[ext['panel'][0],ext['panel'][2]]
    for j,info in zip((0,2),neg):
        if info['pack']:
            v=scenario(U,S,P,H,info['pack'][0],8);assert v['events'][j]
            info['example']=v
    Path(path+'.negative').write_text(json.dumps(neg,separators=(',',':')))
    cases={};amounts=[]
    for mask,radius in [(A,4),(B,7)]:
        counts=[]
        for j in range(6):
            hit=mask&(1<<j);counts.append(int(np.count_nonzero(hit)))
            if counts[-1]:
                g,u,d=np.unravel_index(hit.argmax(),mask.shape)
                w=scenario(U,S,P,H,(g+(8 if radius==7 else 0),u,d),radius)
                assert w['events'][j]
                cases[str(radius)+'_'+str(j)]=w
        amounts.append(counts)
    for j,w in ext['examples'].items():
        test=scenario(U,S,P,H,w['spare_indices'],8)
        assert test['hits']==w['hits']and test['events'][3+j]
        cases['8_'+str(j+3)]=test
    report=dict(tag=tag,n=n,k=k,ties=int(ties),opposite=use_last,verified=nverified,H=H.tolist(),pooled=H.sum(0).tolist(),
                assignments=[A.size,B.size],events=amounts,minima=summary,essential=checked,extra=ext,negative=[[v["lower"],v["upper"]]for v in neg],cases=cases)
    Path(path+'.json').write_text(json.dumps(report,indent=2))
    print(name,'n',n,'verified',nverified,'costs',summary,'at eight',ext['pooled'],'sec',round(time.time()-start,2),flush=True)
    return ties
if __name__=='__main__':
    Path('calc').mkdir(exist_ok=True)
    for tag in sys.argv[1:]:
        if run(tag):run(tag,True)
