"""Check worked measurements against read-only shuffled positions and frozen nominations."""
from pathlib import Path
import os,numpy as np,json
from itertools import combinations
base=Path(os.getenv('STUDY_HOME',Path(__file__).resolve().parents[1]))
def margins(x):return np.sign(x[:,None]-x)
def positions():
    gap=[];observed={}
    for tag in ['C2','C36']:
        with np.load(base/'anchor/input'/(tag+'.npz')) as f:
            U=f['positions'].astype(int);N=f['best'].astype(int)
        slots=N.shape[-1]
        S=[np.setdiff1d(range(slots),row)for row in U]
        assert all(len(j)==16 for j in S)
        pool=np.zeros(7,int);changes=[]
        for panel in range(16):
            a,b=divmod(panel,4);b+=4
            for side in (0,1):
                i,j=(a,b) if side==0 else (b,a)
                marks=N[panel,side]
                z=(marks[:,U[i]]==U[j]).sum(1);pool+=z
                for u,x in enumerate(S[i]):
                    for v,y in enumerate(S[j]):
                        w=z+(marks[:,x]==y)
                        if (margins(z)!=margins(w)).any():
                            xx,yy=(u+1,v+1)if not side else(v+1,u+1)
                            changes.append([a+1,b-3,xx,yy,side,z.tolist(),w.tolist()])
        if tag=='C2':
            # Check the disjoint additions in the submitted tables, without a packing solver.
            ad=[[6,8,3,15,16,8,12,13],[2,6,12,15,6,3,14,14],[8,6,5,14,3,8,16,16]]
            groups=[{(i+1,j+1,r[i],r[j+4])for i in range(4)for j in range(4)}for r in ad]
            assert all(not a&b for a,b in combinations(groups,2))
            assert len(changes)==3
            for group,pair in zip(groups,[[257,256],[241,240],[256,257]]):
                h,=[z for z in changes if tuple(z[:4])in group]
                assert h[4]==1 and h[5][1:3]==[min(pair)]*2 and h[6][1:3]==pair
        elif tag=='C36':
            assert changes==[[2,2,15,3,0,[210,210,228,194,139,170,280],[210,211,228,195,140,170,280]]]
        else:assert not changes
        gap.append(int(min(abs(x-y)for x,y in combinations(pool,2))))
        observed[tag]=changes
    assert min(gap)==101
    return dict(harmful=observed,smallest_gap=gap)
def desktop():
    with np.load(base/'radius/input/gazenear.npz')as f:
        M=f['truth'];R=np.argmin(f['ranks'],axis=-1)
    p=np.where(M[0].any(1))[0][235]
    L=[np.where(M[i*4][:,np.argmax(M[0][p])])[0].item()for i in range(4)]
    B=[np.argmax(M[j][p])for j in range(4)]
    assert (L[3],B[1],B[2])==(70,259,254)
    def count(x,y):
        Z=np.zeros(7,int)
        for panel,mask in enumerate(M):
            i,j=divmod(panel,4)
            a,b=np.where(mask)
            h=np.flatnonzero((a==L[i])&(b==B[j])).item()
            a[h]=x[i];b[h]=y[j]
            assert len(set(a))==len(a) and len(set(b))==len(b)
            Z+=(R[2*panel][:,a]==b).sum(1)+(R[2*panel+1][:,b]==a).sum(1)
        return Z.tolist()
    z=[count(L,B),count(L[:3]+[142],[B[0],184,B[2],B[3]]),count(L[:3]+[40],[B[0],B[1],198,B[3]])]
    assert [v[:3]for v in z]==[[1248,1254,1366],[1249,1248,1368],[1250,1249,1368]]
    return z
def votes():
    out=[0,0]
    for tag in ['walk','eye']:
        p=base/'small/input'
        with np.load(p/(tag+'_key.npz'))as k,np.load(p/(tag+'_draws.npz'))as d:
            assert np.all(d['yes']==k['truth'])
            out[1]+=int(d['yes'].sum());out[0]+=int(d['yes'].size)-int(d['yes'].sum())
    assert out==[3065344,134144]
    w=json.loads((base/'small/proof/eye22.json').read_bytes())[133]
    assert w['s']==[11,3,4,4] and w['u']==[11,19,18,18]
    H=[]
    with np.load(base/'small/input/eye_ranks.npz')as f:r=f['forward'][6].argmin(-1)
    for key in w['W']:
        a=np.frombuffer(bytes.fromhex(key),'u1').reshape(44,8)
        H.append((r[:,a[0]]==a[28]).sum(1).tolist())
    assert H==[[0,1,0,0,0]]*2+[[1,1,0,0,0]]*2
    return dict(negative=out[0],positive=out[1],upper=out[0]*(2/3)**59+out[1]*(2/3)**46,worked=H)
def gait():
    out=[]
    for name in ['gait','stable']:
        p=base/'radius'
        d=json.loads((p/'calc'/(name+'.verified')).read_bytes())
        with np.load(p/'input'/(name+'.npz'))as z:T=z['truth'];r=z['ranks'].argmin(-1)
        def score(A):
            x=np.zeros(7,int)
            for j,m in enumerate(A):
                a,b=np.where(m)
                x+=(r[2*j][:,a]==b).sum(1)+(r[2*j+1][:,b]==a).sum(1)
            return x.tolist()
        assert score(T)==d['H']
        assert T.shape==(16,314,314) and np.all(T.sum((1,2))==298)
        if name=='gait':
            # Exhibit the sign flip by full re-scoring, without relying on participant indices.
            J=1
            col=np.flatnonzero(~T[4*J].any(1))[0]
            changed=False
            for source in np.flatnonzero(T[4*J].any(1)):
                alt=T.copy();sl=slice(4*J,4*J+4)
                alt[sl,col]=alt[sl,source];alt[sl,source]=False
                b=score(alt)
                if b==[3358,3574,3721,3232,2143,1730,3233]:
                    assert (T!=alt).sum()==8
                    changed=True;break
            assert changed
        assert [s[6]for s in d['summary']]==([166,63650] if name=='gait' else [0,0])
        out.append(d)
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    x=dict(walk=votes(),panel=positions(),eye=desktop(),rosters=gait())
    print(x)
    Path(__file__).with_suffix('.json').write_text(json.dumps(x,indent=2))
