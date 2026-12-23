"""Frozen gallery construction and CUDA scoring. No fitting, downloads, or writes to source directories."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

import sys,os,itertools,json,hashlib,collections
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
os.chdir(here);sys.path.insert(0,str(here))
import device as gpu
inputs={}
def path(variable,name):
    p=_directory(variable)/name
    inputs[variable+'/'+name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def norm(x):
    x=np.asarray(x,'d')
    s=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(s>0)
    return x/s
def group(meta,x):
    d=collections.defaultdict(lambda:collections.defaultdict(list))
    for (c,i,*_),v in zip(meta,norm(x),strict=True):
        d[int(c)][int(i)].append(v)
    return {c:{i:norm(np.mean(v,0)) for i,v in g.items()} for c,g in d.items()}
def sources():
    raw=np.load(path('LEGACY_GALLERY','prid_features.npz'))['stage4'].astype('d')
    assert raw.shape==(900,7,2048)
    yield 'P450',group([(i%2,i//2) for i in range(900)],raw.mean(1))
    for name,key in [('P2011','graz'),('Passage','epfl'),('Terrace','terrace')]:
        z=np.load(path('LEGACY_TRANSFER',key+'.npz'))
        yield name,group(z['meta'],z['cls'])
    gt=json.loads(path('LEGACY_CAMERA','ground.json').read_text())['frames'];m=[];x=[]
    for h in range(20):
        z=np.load(path('LEGACY_CAMERA','cache/W%02d_gpu.npz'%h))
        expected=[(c,j,i) for c in range(1,8) for j in [0,1] for i in range(len(gt[f'{h}-{c}-{j}'][0]))]
        assert np.array_equal(z['order'],expected)
        for (c,j,i),v in zip(expected,z['features'],strict=True):
            ident,_,amb,keep=[l[i] for l in gt[f'{h}-{c}-{j}']]
            if ident>=0 and not amb and keep:
                m.append((c,ident));x.append(v)
    yield 'Wild',group(m,x)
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
def main():
    rng=np.random.default_rng(20261220);panels={};audit=[];cache={};templates={}
    for name,data in sources():
        ids={c:rng.permutation(sorted(d)) for c,d in data.items()}
        X={c:np.stack([d[i] for i in ids[c]]) for c,d in data.items()}
        print(name,[len(x) for x in X.values()],flush=True)
        for c,t in X.items():templates[f'{name}_{c}']=t
        for a,b in itertools.combinations(sorted(data),2):
            x=np.vstack([X[a],X[b]]);G=gpu.mul(x,x.T);ref=x@x.T
            delta=np.max(abs(G-ref))
            assert delta<1e-11
            # Suppress sub-ulp CPU/GPU differences before neighborhood construction.
            G=np.round(G,10)
            ref=np.round(ref,10)
            neq=int(np.count_nonzero(G!=ref))
            for (i,j),ss,check in zip([(a,b),(b,a)],matrices(G,len(X[a])),matrices(ref,len(X[a])),strict=True):
                key=f'{name}_{i}_{j}';n,m=len(ids[i]),len(ids[j])
                p=np.stack(ss);q=np.stack(check)
                ranks=gpu.ranks(p.reshape(-1,m)).reshape(p.shape)
                cpu=np.argsort(-q.astype('f4'),axis=2,kind='stable')
                assert np.array_equal(np.argsort(ranks,axis=2),cpu)
                pred=np.argmin(ranks,axis=2)
                # Only now use reference cross-links for the hidden oracle.
                lookup={int(y):k for k,y in enumerate(ids[j])}
                y=np.array([lookup.get(int(z),-1) for z in ids[i]])
                v=int((y>=0).sum());tie=int((np.sum(p.astype('f4')==p.astype('f4').max(2,keepdims=True),axis=2)>1).sum())
                panels[key]=dict(n=n,m=m,mates=v,y=y.tolist(),calls=pred.tolist())
                cache[key]=ranks
                audit.append(dict(key=key,entries=ranks.size,max_dot_error=float(delta),rounding_changes=neq,top_ties=tie))
    print('panels',len(panels),'ranks',sum(r['entries'] for r in audit),'ties',sum(r['top_ties'] for r in audit),gpu.name,gpu.launched)
    Path('panels.json').write_text(json.dumps(dict(names=names,panels=panels)))
    np.savez_compressed('templates.npz',**templates)
    np.savez_compressed('ranks.npz',**cache)
    Path('gpu.json').write_text(json.dumps(dict(inputs=inputs,device=gpu.name,driver=gpu.version.value,kernels=gpu.launched,checks=audit),indent=2))
if __name__=='__main__':
    try:main()
    finally:gpu.close()

