"""Blind recheck of frozen acquisitions at cap q instead of q-1. No truth input to diagnose()."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parent/'large'
def read(f):return json.loads((root/f).read_bytes())
ii,jj=np.triu_indices(4,1)
def sig(H):return np.sign(H[...,ii]-H[...,jj])
def diagnose(paid,X,N,mode,check=False):
    # paid -1 for unobserved, 0/1 for terminal no/yes
    slots=X.copy(); q=8;k=slots.shape[1]
    I=np.arange(64).reshape(8,8,1)
    def board(a):
        x=np.zeros(paid.shape,bool)
        x[I,a[:8,None,:],a[None,8:,:]]=True
        return x
    t=board(slots)
    err=(paid!=-1)&(paid!=t);c=int(err.sum())
    assert c<=7
    F,B=N
    def total(a):
        m=board(a)
        return np.stack([np.take_along_axis(m[:,None],F[...,None],3).sum((2,3)),np.take_along_axis(m.transpose(0,2,1)[:,None],B[...,None],3).sum((2,3))],axis=1)
    H=total(slots);pool=H.sum((0,1))
    sp=[np.setdiff1d(np.arange(paid.shape[1+(i>=q)]),s) for i,s in enumerate(slots)]
    rs=Counter();witness=[];directions=np.zeros((64,2),bool);reversals=directions.copy();P=np.arange(8)
    E=np.flatnonzero(err.any((1,2)))
    dscore=np.where(paid<0,0,1-2*paid)
    def one(l,r):
        el=P*8+r if l is None else l*8+P
        if l is not None and r is not None:
            el=np.union1d(el,P*8+r)
            if not np.isin(E,el).all() or len(E)!=c:return
            # Each of these panels must cost exactly one in total.
            # Each anchor mismatch must itself be a moved deleted or newly added cell.
            x,y=np.nonzero(err[E[0]])
            a,b=divmod(E[0],q)
            p=np.arange(k)
            for e in E:
                a,b=divmod(e,q);x,y=np.nonzero(err[e]);assert len(x)==len(y)==1
                old=(slots[a]==x[0])&(slots[8+b]==y[0])
                new=((x[0]in sp[a]) if a==l else (slots[a]==x[0])) & ((y[0]in sp[8+b]) if b==r else (slots[8+b]==y[0]))
                p=p[(old|new)[p]]
            if not len(p):return
        else:p=np.arange(k)
        x=[-1]if l is None else sp[l];y=[-1]if r is None else sp[8+r]
        who,u,v=[a.ravel()for a in np.meshgrid(p,x,y,indexing='ij')]
        a,b=el//8,el%8
        x0=slots[a[:,None],who];y0=slots[8+b[:,None],who]
        x1=x0.copy();y1=y0.copy()
        if l is not None:x1[a==l]=u
        if r is not None:y1[b==r]=v
        dis=c+(dscore[el[:,None],x1,y1]-dscore[el[:,None],x0,y0]).sum(0)
        pick=np.flatnonzero(dis<=8)
        if not len(pick):return
        def link(x,y):
            X,Y=x[:,pick],y[:,pick]
            return np.stack([F[el[:,None],:,X]==Y[...,None],B[el[:,None],:,Y]==X[...,None]],axis=2)
        delta=link(x1,y1).astype(int)-link(x0,y0)
        if mode=='panel':
            test=sig(H[el,None]+delta);ref=sig(H[el,None]);ax=(0,2,3)
            directions[el]|=(test!=ref).any((1,3));reversals[el]|=(test*ref<0).any((1,3))
            pooled=sig(pool+delta.sum((0,2)))
            rs['samePool']+=int((pooled!=sig(pool)).any())
            rs['sameRev']+=int((pooled*sig(pool)<0).any())
        else:
            test=sig(pool+delta.sum((0,2)));ref=sig(pool);ax=(1,)
        ch=(test!=ref).any(ax);rev=(test*ref<0).any(ax)
        assert (dis[pick][ch]==8).all()
        kind='two'if len(el)==15 else 'one'
        rs[kind+'Rivals']+=len(pick);rs[kind+'Change']+=int(ch.sum());rs[kind+'Strict']+=int(rev.sum())
        for n in range(len(pick)):
            z=pick[n]
            if not ch[n]and not check:continue
            if ch[n]and not check and any(w[-1]==bool(rev[n])for w in witness):continue
            m=slots.copy()
            if l is not None:m[l,who[z]]=u[z]
            if r is not None:m[8+r,who[z]]=v[z]
            assert int(((paid!=board(m))&(paid!=-1)).sum())==dis[z]
            if mode=='panel':base,alt=sig(H),sig(total(m))
            else:base,alt=sig(pool),sig(total(m).sum((0,1)))
            assert np.any(base!=alt)==ch[n] and np.any(base*alt<0)==rev[n]
            if ch[n]:witness.append((l,r,int(who[z]),int(u[z]),int(v[z]),bool(rev[n])))
    for e in range(8):one(e,None);one(None,e)
    if c==7:
        for l,r in np.ndindex(8,8):one(l,r)
    rs['direction']=int(directions.sum());rs['reversal']=int(reversals.sum())
    return c,rs,witness
