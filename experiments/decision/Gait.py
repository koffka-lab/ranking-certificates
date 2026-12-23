"""Paired post hoc analysis of the authenticated archive, no new answers or choices of policy."""
from pathlib import Path
import numpy as np, json, csv, sys, hashlib, itertools
from functools import lru_cache
D=Path(__file__).resolve().parent
root=D.parent/'large'
names=['identity','panels','pooled','winner']
assert __debug__
@lru_cache(None)
def depth(w,v,c):
    if len({x for x,y in zip(c,w) if y})<2:return 0
    options=[]
    for i in range(len(w)):
        if v[i]*w[i]==0:continue
        nv=list(v);nv[i]-=1
        options.append(1+max(depth(tuple(max(0,x-int((i==j)!=reply))for j,x in enumerate(w)),tuple(nv),c)for reply in (True,False)))
    return min(options)
@lru_cache(None)
def fixed(w,v,c):
    edges=[(i,j,w[i]+w[j]-1)for i in range(len(c))for j in range(i)if c[i]!=c[j]]
    if not edges:return 0
    feasible=(sum(z) for z in itertools.product(*(range(t+1)for t in v))if all(z[i]+z[j]>=r for i,j,r in edges))
    return min(feasible)
def cls(outputs):
    codes={}
    return tuple(codes.setdefault(x,len(codes))for x in outputs)
def evaluate():
    rows=[];x,y=np.triu_indices(7,1)
    def sig(v):return np.sign(v[...,x]-v[...,y]).astype('i1').tobytes()
    for t in range(16):
        tag=f'gait{t:02d}'
        for f,digest in json.loads((root/'proof'/f'{tag}.seal').read_bytes()).items():
            assert hashlib.sha256((root/f).read_bytes()).hexdigest()==digest
        with np.load(root/'input'/f'{tag}_ranks.npz')as z:
            L,R=[z[k].argmin(-1)for k in ('left','right')]
        with np.load(root/'input'/f'{tag}_key.npz')as z:
            truth=z['truth']
        @lru_cache(None)
        def scores(h):
            slots=np.frombuffer(bytes.fromhex(h),np.uint8).reshape(16,-1)
            a,b=slots[:8].repeat(8,0),np.tile(slots[8:],(8,1))
            H=np.stack([(X[np.arange(64)[:,None,None],np.arange(7)[None,:,None],u[:,None,:]]==v[:,None,:]).sum(-1) for X,u,v in ((L,a,b),(R,b,a))],1)
            Z=H.sum((0,1))
            return sig(H),sig(Z),(Z==Z.max()).tobytes(),bool(truth[np.arange(64)[:,None],a,b].all()),Z.tolist()
        reports=json.loads((root/'proof'/f'{tag}.json').read_bytes())
        for ix,r in enumerate(reports):
            W=r['W'];labels=[scores(h)for h in W]
            assert sum(v[3] for v in labels)==1
            if (t,ix)==(0,44):
                first=[4058,4283,4449,4321,2611,2461,4282]
                second=[4059,4285,4451,4323,2613,2461,4291]
                assert [q[4]for q in labels]==[first,second,first]
                assert (r['s'],r['u'],r['initial'])==([1,6,1],[7,2,7],25863)
            w,v=tuple(r['s']),tuple(r['u'])
            row=dict(roster=t,run=ix,design='ordinary'if ix<32 else 'targeted',initial=r['initial'],possible=len(W))
            if len(W)>1:assert [8-j for j in W.values()]==list(w)
            for j,key in enumerate(names):
                c=tuple(range(len(W)))if j==0 else cls(h[j-1]for h in labels)
                a,b=(depth(w,v,c),fixed(w,v,c))if len(W)>1 else (0,0)
                assert 0<=a<=b and (a==0)==(len(set(c))==1)
                if j==0 and len(W)>1:
                    assert a==sum(w)-1 and b==a+(len(w)-2)*max(0,max(s-u-1 for s,u in zip(w,v)))
                if j in (1,2):
                    old=r['panel'if j==1 else'pooled']
                    assert a==old['A']and b==old['B']and c==cls(old['g'])
                    row[key+'_actual']=len(old['adaptive'])
                row[key+'_n']=len(set(c));row[key+'_A']=a;row[key+'_B']=b
            rows.append(row)
    assert len(rows)==887
    return rows
def summarize(rows):
    S={}
    for g in ('ordinary','targeted','all'):
        T=[r for r in rows if g=='all'or r['design']==g]
        many=[r for r in T if r['possible']>1]
        out=S[g]={'runs':len(T),'many':len(many),'initial':sum(r['initial']for r in T)}
        for k in names:
            a,b=[sum(r[k+'_'+z] for r in T)for z in ('A','B')]
            out[k]=dict(A=a,B=b,settled=sum(r[k+'_n']==1 for r in many),
                       adaptiveLessThanIdentity=sum(r[k+'_A']<r['identity_A']for r in T),
                       actual=sum(r[k+'_actual']for r in T)if k+'_actual'in T[0]else None)
    assert (S['all']['many'],S['all']['pooled']['settled'],S['all']['panels']['settled'])==(459,452,110)
    # Ratio of totals with roster resampling, all trials for a given roster stay together.
    tbl=np.array([[sum(r['possible']>1 and (z=='any'or r[z+'_n']==1)for r in rows if r['roster']==t)for z in ['any','panels','pooled','winner']]for t in range(16)])
    draw=tbl[np.random.default_rng(482117).integers(0,16,(20000,16))].sum(axis=1)
    assert (draw[:,0]>0).all()
    ratios=draw[:,1:]/draw[:,0,None]
    S['rosterCounts']=tbl.tolist()
    S['resampling']=np.quantile(np.column_stack([ratios,ratios[:,1]-ratios[:,0]]),[.025,.975],axis=0).tolist()
    return S
if __name__=='__main__':
    rows=evaluate();s=summarize(rows)
    file=D/'Gait.csv';summary=D/'Gait.json'
    if '--save'in sys.argv:
        with file.open('w',newline='')as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
        summary.write_text(json.dumps(s,indent=2))
    with file.open(newline='')as f:assert list(csv.DictReader(f))==[{k:str(v)for k,v in row.items()}for row in rows]
    assert json.loads(summary.read_bytes())==s
    print('PASS reconstructed gait decisions and exact costs',s)
