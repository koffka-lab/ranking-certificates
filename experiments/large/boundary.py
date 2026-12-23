"""Post hoc enumeration of all alternative assignments at the first ambiguous full-board radius."""
import numpy as np,os,sys,json,collections
from pathlib import Path
sys.path.insert(0,os.getcwd())
from check import hits,stats,board,csvwrite,ind
from overlays import tags
def inspect(t):
    T=np.load('input/'+t+'_key.npz')['truth'];k=int(T[0].sum())
    with np.load('input/'+t+'_ranks.npz')as z:
        N=[z['left']==1,z['right']==1]
    H=hits(T,N);S,R=stats(H)
    c=collections.Counter();example={}
    for d,v in np.ndindex(2,8):
        I=np.arange(8)*8+v if d else 8*v+np.arange(8)
        Z=T[I[0]].T if d else T[I[0]]
        a=np.flatnonzero(Z.any(1));b=np.flatnonzero(~Z.any(1))
        old=np.repeat(a,len(b));new=np.tile(b,len(a))
        obs=[];positions=[];who=[]
        for e in I:
            h=T[e].T if d else T[e]
            assert np.array_equal(h.any(1),Z.any(1))
            y=h[old].argmax(1);who.append(y)
            for side in [0,1]:
                J=N[side][e]
                def col(x):return J[:,x,y] if side==d else J[:,y,x]
                obs.append((col(new).astype(int)-col(old)).T)
                positions.append(2*e+side)
        D=np.stack(obs,1)
        a0,a1=np.triu_indices(7,1)
        base=H[positions];cand=base+D
        B=H.sum(0)[None,:]+D.sum(1)
        c['alternatives']+=len(old)
        for name,J,ref,top in [('panels',cand,S[positions],R[positions]),('pooled',B,S[-1],R[-1])]:
            f=np.sign(J[...,a0]-J[...,a1]);leader=J==J.max(-1,keepdims=True)
            for metric,mat in [('different',f!=ref),('reversal',f*ref<0),('leaders',leader!=top)]:
                mask=mat.reshape(len(old),-1).any(1)
                c[name+'_'+metric]+=int(mask.sum())
                if mask.any()and name+metric not in example:
                    idx=int(mask.argmax())
                    example[name+metric]=dict(view=v,side=d,old=int(old[idx]),new=int(new[idx]),hits=H.sum(0).tolist(),other=B[idx].tolist())
            # Direct rescore one changed and one unchanged example for each support and endpoint where possible.
            pick={0,len(old)-1,int((f!=ref).reshape(len(old),-1).any(1).argmax()),int((f*ref<0).reshape(len(old),-1).any(1).argmax())}
            for idx in pick:
                M=T.copy();links=np.array(who)[:,idx];X=old[idx];Y=new[idx]
                if d:M[I,links,X]=0;M[I,links,Y]=1
                else:M[I,X,links]=0;M[I,Y,links]=1
                assert (M!=T).sum()==16 and (M.sum((1,2))==k).all()
                # A common reply transcript is their intersection.
                assert (T&~M).sum()==(M&~T).sum()==8
                Q=hits(M,N)
                assert np.array_equal(Q[positions],cand[idx]) and np.array_equal(Q.sum(0),B[idx])
    assert c['alternatives']==8*k*(T.shape[1]+T.shape[2]-2*k)
    return dict(tag=t,**c),example
def tieaudit():
    out={}
    for tag,items in ind.get('TieSlots.json').items():
        T=np.load('input/'+tag+'_key.npz')['truth'];k=int(T[0].sum())
        with np.load('input/'+tag+'_ranks.npz')as z:
            N=[z['left']==1,z['right']==1]
        alt=[x.copy()for x in N]
        for e,d,m,x,u,v in items:
            assert N[d][e,m,x,u]
            alt[d][e,m,x,u]=0;alt[d][e,m,x,v]=1
        Ws=[v['W']for v in ind.get('proof/'+tag+'.json')];c=collections.Counter()
        for W in Ws:
            F=[];G=[]
            for key in W:
                X=board(key,k,T.shape);U=hits(X,N);V=hits(X,alt)
                c['assignments']+=1;c['changedHits']+=int((U!=V).any())
                f=stats(U)[0];g=stats(V)[0]
                c['changedOrders']+=int((f!=g).any())
                F.append(f.tobytes());G.append(g.tobytes())
            c['listsChanged']+=int(F!=G)
        A=hits(T,N);B=hits(T,alt)
        c['referenceHitChanges']=int((A!=B).sum())
        c['refChanges']=int((stats(A)[0][:-1]!=stats(B)[0][:-1]).sum())
        c['refPooledChanges']=int((stats(A)[0][-1]!=stats(B)[0][-1]).sum())
        out[tag]=dict(c)
    return out
if __name__=='__main__':
    d=[];eg={}
    for t in tags():
        r,eg[t]=inspect(t);d.append(r)
    csvwrite('Boundary.csv',d)
    Path('Examples.json').write_text(json.dumps(eg,indent=2))
    z=tieaudit();print(z)
    Path('Tie.json').write_text(json.dumps(z,indent=2))
