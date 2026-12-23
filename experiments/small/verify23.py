"""Read the key only in this post-seal audit. Reconstruction by edge-disjoint paths and cycle constraints."""
from pathlib import Path
import sys, os, csv, hashlib, json, numpy as np
from collections import Counter
sys.path.insert(0,os.getcwd())
from independent import get,infer,search,bound
from oracle23 import exact,installed_plan_depth,partition
import policy23 as plan
from prior23 import result as previous
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def board(x,q,k,shape):
    V=np.frombuffer(bytes.fromhex(x),'u1').reshape(2*q,k)
    M=np.zeros(shape,bool)
    M[np.arange(q*q).reshape(q,q,1),V[:q,None,:],V[None,q:,:]]=True
    return M
def hits(M,N):
    return np.stack([np.take_along_axis(X[:,None,:,:],R[:,:,:,None],3)[:,:,:,0].sum(2)for X,R in zip((M,M.transpose(0,2,1)),N)],axis=1).reshape(-1,5)
def signs(H):
    i,j=np.triu_indices(5,1)
    return np.sign(H[:,i]-H[:,j]).astype('i1')
def vectors(n,q):
    p='input/'+n;Q=get(p+'.json')['q']
    I=[i*Q+j for i in range(q)for j in range(q)]
    T=np.load(p+'_key.npz')['truth'][I]
    N=[]
    with np.load(p+'_ranks.npz')as a:
        for d in ['forward','backward']:
            R=a[d][I];assert np.all(np.sort(R,axis=3)==np.arange(1,R.shape[-1]+1))
            N.append(np.nonzero(R==1)[3].reshape(R.shape[:3]))
    return T,N,I
def verify(n,q,rows,projs,writer):
    T,N,I=vectors(n,q);H=hits(T,N);truth=signs(H)
    p='input/'+n;name='proof/'+n+str(q)
    c=Counter(ties=int((truth==0).sum()),comparisons=truth.size,weak_with_tie=int((truth==0).any(1).sum()),all_tied=int((truth==0).all(1).sum()))
    for i,h0 in enumerate(H):writer.writerow([n,q,i//2,i%2,*h0])
    with np.load(p+'_draws.npz')as a:Ys=a['yes'][:,I];Cs=a['cost'][:,I]
    tasks=[r for a in ['plans','targets'] for r in get(p+'_'+a+'.json')if r['q']==q]
    logs=get(name+'.json')
    with np.load(name+'.npz')as z:masks=z['mask'];orders=z['orders']
    assert len(tasks)==len(rows)==len(logs)==len(masks)==len(orders)//2
    for t,(r,h,w) in enumerate(zip(tasks,rows,logs)):
        Y=Ys[r['run']].copy();C=Cs[r['run']].copy()
        for e,i,j,v in r['force']:
            assert T[e,i,j]!=v
            Y[e,i,j]=v;C[e,i,j]=59 if v else 46
        assert (Y!=T).sum()==len(r['force'])==h['faults']<q and h['case']==t and r['law']==h['law']and h['stream']==r['run']
        K=np.unpackbits(masks[t])[:T.size].reshape(T.shape).astype(bool)
        k=infer(K,Y,q)
        assert k==h['k'] and (T.sum((1,2))==k).all()and K.sum()==h['initial']and 3*C[K].sum()==h['v0']
        W=search(K,Y,k,q);assert W==w['W'];bound(W,q,k)
        M=np.stack([board(x,q,k,T.shape)for x in w['W']])
        assert (M==T).all((1,2,3)).sum()==1 and len(M)==h['worlds']
        assert list(((M!=Y)&K).sum((1,2,3)))==list(w['W'].values())
        F=[signs(hits(X,N))for X in M];g=partition(f.tobytes()for f in F)
        assert h['unclipped']==previous(s=w['s'],u=w['u'],g=g)
        assert list(g)==w['g'] and len(set(g))==h['outputs']
        s=tuple(q-x for x in w['W'].values());u=[];avail=[];y=[]
        if len(M)>1:
            for X in M:
                area=X&(M.sum(0)==1)
                assert area.sum()==q
                y.append(int((area&K&Y).sum()))
                avail.append([tuple(map(int,i))for i in np.argwhere(area&~K)])
            u=list(map(len,avail))
            assert list(s)==w['s']and y==w['y']and w['u']==u
            assert min(y)>0 and sum(y)<=q
            a,b=exact(s,u,g);assert (a,b)==(h['A'],h['B'])
            if len(set(g))>1:
                assert a==plan.adaptive(s,u,y,g)[0]
                spec=plan.adaptive(s,u,y,g)[1]
                assert installed_plan_depth(s,u,g,avail,spec,plan.next_slot)==a
                z=plan.fixed(s,u,g)
                assert sum(z)==b and all(z[i]+z[j]>=s[i]+s[j]-1 for i in range(len(s))for j in range(i)if g[i]!=g[j])
                seq=[v for i,m in enumerate(z)for v in avail[i][:m]]
                c['trees']+=1
            c['multiple']+=1
        else:assert h['A']==h['B']==0
        for d,mode in enumerate(['adaptive','prefix']):
            alive=list(s);paid=K.copy();op=[r0.copy()for r0 in avail];pos=0
            for ell,step in enumerate(w[mode]):
                assert len({l for l,b in zip(g,alive)if b>0})>=2
                v=tuple(step[:3]);bit=step[3];assert not paid[v]and Y[v]==bit
                if d:assert v==seq[ell]
                else:
                    j=plan.next_slot(alive,g,op,spec,pos)
                    assert op[j].pop(0)==v
                    pos+=int(bit and j==spec[0])
                paid[v]=True
                alive=[a-int(D[v]!=bit)for a,D in zip(alive,M)]
                alive=[max(0,a)for a in alive]
            assert {f.tobytes()for f,a in zip(F,alive)if a>0}=={truth.tobytes()}
            assert np.array_equal(orders[2*t+d],truth.ravel())
            assert h[mode]==paid.sum()-K.sum()<=h['B' if d else 'A']and h['v_'+mode]==3*C[paid].sum()
            c['checked']+=1
        if r['law']=='controlled':
            d=r['side']
            for j in range(q):
                e=j*q if d else j
                U=partition(f[2*e+d].tobytes()for f in F)
                rr=projs[t,e]
                assert rr['unclipped']==previous(s,u,U)
                assert rr['reverse']==d and rr['pattern']=='.'.join(map(str,U))
                assert rr['outputs']==len(set(U))and rr['double_pair']==int(len(set(U))==2 and U.count(0)==2)
                a,b=exact(s,u,U);assert (a,b)==(rr['A'],rr['B'])
                aa,spec=plan.adaptive(s,u,y,U);assert aa==a and sum(plan.fixed(s,u,U))==b
                if a:assert installed_plan_depth(s,u,U,avail,spec,plan.next_slot)==a
                c['projections']+=1
        if t%100==99:print(n,q,t+1,flush=True)
    return dict(c)
def readcsv(f):
    with open(f,newline='')as fp:return [{k:int(x)if x.isdigit()else x for k,x in r.items()}for r in csv.DictReader(fp)]
if __name__=='__main__':
    for p,h in get('Seal.json').items():assert digest(p)==h
    rows=readcsv('Trials.csv');P={(x['case'],x['panel']):x for x in readcsv('Projections.csv')}
    results={}
    with open('Hits.csv','w',newline='')as f:
        out=csv.writer(f);out.writerow(['source','q','panel','reverse','cos','s_norm','csls','dual','reciprocal'])
        for n,q in [('walk',8),('eye',8),('eye',22)]:
            results[n+str(q)]=verify(n,q,[x for x in rows if x['tag']==n and x['q']==q],P,out)
            print(results[n+str(q)],flush=True)
    assert len(rows)==640+sum(r["law"] not in ("spread","linked","one","replace","controlled") for r in rows) and len(P)==7040
    Path('Verified.json').write_text(json.dumps(results,indent=2))
