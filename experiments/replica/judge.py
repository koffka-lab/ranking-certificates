"""Paired review costs. Independently replay every observed gap and construct persistent responses."""
import numpy as np,sys,os,json,itertools,time
from pathlib import Path
sys.path.insert(0,os.getcwd())
import events,choose
def separate(q,w):
    # Physical panel cells by which reference match would be lost.
    A=[set(a*q+j for j in range(q))for a in range(q)]
    B=[set(range(b,q*q,q))for b in range(q)]
    D=A+B+[a|b for a in A for b in B]
    def play(mult,back,clean):
        remaining=[i for i,v in enumerate(w)if v]
        if clean:remaining=[i for i in remaining if not any(D[j]<D[i] for j in remaining)]
        saved=remaining.copy();seq=[]
        while remaining:
            weight=[0]*(q*q)
            for j in remaining:
                for h in D[j]:weight[h]+=w[j]if mult else 1
            z=max(range(q*q),key=lambda h:(weight[h],h if back else -h))
            seq.append(z)
            remaining=[j for j in remaining if z not in D[j]]
        v=set(seq)
        for x in reversed(seq):
            if all(D[j]&(v-{x})for j in saved):v.remove(x)
        assert all(D[j]&v for j,a in enumerate(w)if a)
        return sorted(v)
    return [play(m,r,c)for c,r,m in itertools.product((0,1),repeat=3)]
def certify(U,P,u,j,w,info):
    q=len(U)//2;k=U.shape[1];s=P.shape[-1]-k
    paths=separate(q,w)
    assert paths==[sorted(z)for z in info['paths']]
    # Row and column subsets define a clique in the safe complement. Independently build
    # coverage from deleted positives of each family, without reference to the formula.
    H,W,flags,tests=events.independently(U,P,u)
    assert np.array_equal(W[:,j],w)
    links=np.arange(q*q)
    original=np.stack([U[links//q,u],U[q+links%q,u]])
    reference=info['exact']
    masks=[];allbad=np.flatnonzero(flags[:,j])
    assert len(allbad)>0
    for h in allbad:
        same=(tests[links//q,h]==original[0])&(tests[q+links%q,h]==original[1])
        masks.append(~same)
    D=np.array(masks)
    for v in paths+[list(reference)]:assert D[:,list(v)].any(1).all()
    # Exact lower bound by unselected-view sets of size q-t+1 from actual deleted cells.
    target=q-len(reference)+1
    for left in itertools.combinations(range(q),target):
        # Any safe rectangle of this size would omit these left endpoints and at least target right endpoints.
        if any(w[a]for a in left):continue
        available=[b for b in range(q)if not w[q+b]and not any(w[2*q+q*a+b]for a in left)]
        assert len(available)<target
    # For every indispensable positive supply a distinct rival surviving the loss of that positive.
    replies=[]
    for v in reference:
        essential=np.flatnonzero(D[:,v]&(D[:,list(reference)].sum(1)==1))
        assert len(essential)
        h=int(allbad[essential[0]])
        R=tests[:,h]
        a={(e,int(U[e//q,u]),int(U[q+e%q,u]))for e in range(q*q)}
        b={(e,int(R[e//q]),int(R[q+e%q]))for e in range(q*q)}
        drop=sorted(a-b);add=sorted(b-a);d=len(drop)
        assert len(add)==d and d in [q,2*q-1]
        common=(a-set(drop[:(d+1)//2]))|set(add[:d//2])
        assert len(common^a)==len(common^b)==d
        assert all(z[0]==v or z[0]not in reference for z in drop)
        replies.append([v,h,d])
    info['drop_witnesses']=replies
    return H,W
def run(tag,out='calc',src='input'):
    folder=Path(out);name=folder/tag;start=time.time()
    if Path(str(name)+'.json').exists():return
    log=[];proofs={};record={}
    with np.load(Path(src)/(tag+'.npz'))as z:
        for q,s in itertools.product((4,8),(4,16)):
            base=str(q)+'_'+str(s);U=z[base+'U'];B=z[base+'P'];k=U.shape[1]
            for tie in range(1+int(np.any(B[...,0]!=B[...,1]))):
                P=B[...,tie];cfg=base+'_'+str(tie)
                H,W=events.classify(U,P)
                record[cfg+'hits']=H;record[cfg+'threat']=W
                # Independent rescore of a designated person in every roster and design.
                H0,W0,*_=events.independently(U,P,int(tag[1:])%k)
                assert np.array_equal(H,H0) and np.array_equal(W[:,int(tag[1:])%k],W0)
                for budget in (q,2*q-1):
                    stop=2*q if budget==q else q*(2+q)
                    costs=np.zeros((6,k,7),'i2')
                    for j in range(6):
                        for u in range(k):
                            w=list(map(int,W[:stop,u,j]))
                            if budget==q:
                                left=np.count_nonzero(w[:q]);right=np.count_nonzero(w[q:])
                                size=max(left,right)
                                g=w+[0]*(q*q)
                                assert all(len(choose.greedy(q,sum(1<<i for i,a in enumerate(w)if a),wt))==size for wt in (None,g))
                                vals=(size,)*7;info=None
                            else:
                                vals,info=choose.evaluate(q,w)
                                # Independent bound with side choice reversed, on the complete conflict graph.
                                bits=sum(1<<i for i,v in enumerate(w)if v)
                                assert choose.complement(q,bits)[0]==vals[0]
                            costs[j,u]=vals
                            if info is not None:
                                hh,ww=certify(U,P,u,j,w,info)
                                assert np.array_equal(H,hh)and np.array_equal(W[:,u],ww)
                                proofs[f'{cfg}_{j}_{u}']=info
                        c=costs[j].sum(0).tolist()
                        log.append([tag,k,q,s,tie,budget,j,*c,int((costs[j,:,3]>costs[j,:,0]).sum())])
                    record[cfg+'cost'+str(budget)]=costs
    np.savez_compressed(str(name)+'.npz',**record)
    Path(str(name)+'.json').write_text(json.dumps(dict(rows=log,gaps=proofs),separators=(',',':')))
    if len(proofs)or int(tag[1:])%20==1:print(tag,'gaps',len(proofs),'sec',round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:run(a)
