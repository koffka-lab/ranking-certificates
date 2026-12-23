"""First implementation. Evaluate hit changes of every eligible move in packed matrices."""
import json,os,sys,hashlib,itertools,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
from measure import tags,sha
def read(t,flip=False):
    with np.load('input/'+t+'.npz')as a:T=a['truth'];V=a['ranks']
    if flip:
        for e,d,m,p,*ys in json.load(open('input/'+t+'.json'))['top_ties']:
            r=V[2*e+d,m,p];assert r[ys[0]]==1
            r[ys[0]],r[ys[-1]]=r[ys[-1]],r[ys[0]]
    return T,V
def arrange(T):
    a,b=np.where(T[0])
    R=np.stack([T[i][a].argmax(1)for i in range(4)])
    L=np.stack([T[4*i][:,b].argmax(0)for i in range(4)])
    U=np.vstack([L,R])
    for e,X in enumerate(T):
        assert X.sum()==len(a)and X[L[e//4],R[e%4]].all()
    Z=np.stack([np.setdiff1d(np.arange(T.shape[1]),r)for r in U])
    return U,Z
def groups():
    for i in range(8):yield (i,)
    yield from itertools.product(range(4),range(4,8))
A,B=np.triu_indices(7,1)
def compare(ref,Y):
    a=ref[A]-ref[B];b=Y[:,A]-Y[:,B]
    C=(np.sign(b)!=np.sign(a[:,None])).any(1)
    D=((b*a[:,None])<0).any(1)
    L=((Y==Y.max(axis=1,keepdims=True))!=(ref==ref.max())[None,:,None]).any(1)
    return np.stack([C,D,L]).transpose(1,2,0)
def calc(T,V):
    U,Z=arrange(T);k=U.shape[1];s=Z.shape[1]
    # M[panel,probe,partner,rule,direction]
    M=(V==1).reshape(16,2,7,*T.shape[1:])
    J=np.stack([M[:,0],M[:,1].transpose(0,1,3,2)],axis=1).transpose(0,3,4,1,2).astype('i2')
    H=(J*T[:,:,:,None,None]).sum(axis=(1,2))
    responses=[];examples={};regions=[]
    for roles in groups():
        rank=len(roles);total=k*s**rank
        P=U.copy()
        people=np.repeat(np.arange(k),s**rank)
        cells=[np.tile(np.repeat(np.arange(s),s**(rank-l-1)),k*s**l)for l in range(rank)]
        codes={v:Z[v,c]for v,c in zip(roles,cells)}
        contest=np.zeros((2,7,total),'i4');flag=np.zeros((2,total,3),bool)
        for e in range(16):
            i,j=divmod(e,4);j+=4
            if i not in roles and j not in roles:continue
            x,y=P[i,people],P[j,people]
            D=(J[e,codes.get(i,x),codes.get(j,y)]-J[e,x,y]).transpose(1,2,0)
            contest+=D
            for d in [0,1]:flag[d]|=compare(H[e,d],H[e,d,None,:,None]+D[d][None,:,:])[0]
        mask=np.empty((total,6),bool)
        mask[:,:3]=flag.any(0)
        G=H.sum((0,1));G1=G[:,None]+contest.sum(0)
        mask[:,3:]=compare(G,G1[None,:,:])[0]
        for b in range(6):
            key=str(rank)+'_'+str(b)
            if mask[:,b].any()and key not in examples:
                m=int(np.argmax(mask[:,b]))
                examples[key]=dict(roles=list(roles),person=int(people[m]),spares=[int(a[m]) for a in cells],before=G.tolist(),after=G1[:,m].tolist())
        responses.append(np.packbits(mask,axis=1).ravel());regions.append([*roles,total,*mask.sum(0).tolist()])
    return H,np.concatenate(responses),examples,regions
def run(t):
    T,V=read(t);H,packed,ex,g=calc(T,V)
    p='calc/'+t
    Path(p+'.json').write_text(json.dumps(dict(groups=g,examples=ex,H=H.tolist()),separators=(',',':')))
    np.savez_compressed(p+'.npz',flags=packed)
    Path(p+'.seal').write_text(json.dumps({v:sha(v)for v in [p+'.json',p+'.npz','input/'+t+'.npz','input/'+t+'.json']}))
    print(t,len(packed),len(ex),flush=True)
if __name__=='__main__':
    Path('calc').mkdir(exist_ok=True)
    for t in sys.argv[1:] or tags:run(t)
