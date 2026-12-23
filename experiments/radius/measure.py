from pathlib import Path
import os,sys,json,itertools,hashlib
import numpy as np
sys.path.insert(0,os.getcwd())
import signals
tags=['gait','gazenear','gazelater','vrnear','vrlater']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(t,F,stats):
    import score,device
    rng=np.random.default_rng(75013+tags.index(t))
    common=rng.permutation(sorted(F));spare=16 if len(common)>=48 else len(common)//4
    k=len(common)-2*spare;n=k+spare;assert k>=2 and n<65535
    # Randomized identity positions, names taken only from their row in the permutation.
    slots=np.stack([rng.permutation(np.r_[0:k,k+d*spare:k+(d+1)*spare])for d in range(2)for _ in range(4)])
    feature=[ [np.stack([F[common[u]][j//4][j%4][l]for u in row])for l in range(3)]for j,row in enumerate(slots)]
    T=[];ranks=[];diff=0;ties=[];dims=[v.shape[1]for v in feature[0]]
    for e,(i,j)in enumerate(itertools.product(range(4),range(4,8))):
        M=slots[i][:,None]==slots[j][None,:];T.append(M)
        assert M.sum()==k
        gpu=[];cpu=[]
        for l,r in zip(feature[i],feature[j]):
            X=np.vstack([l,r]);G=device.mul(X,X.T);B=X@X.T
            diff=max(diff,float(np.max(abs(G-B))));assert diff<1e-11
            gpu.append(G.round(10));cpu.append(B.round(10))
        for d,(A,B)in enumerate(zip(score.matrices(gpu[0],n),score.matrices(cpu[0],n),strict=True)):
            def full(q,V):return np.array(q+[(x[:n,n:].T if d else x[:n,n:])for x in V[1:]],'f4')
            X=full(A,gpu);Y=full(B,cpu)
            R=device.ranks(X.reshape(-1,n)).reshape(7,n,n)
            assert np.array_equal(R,1+np.argsort(np.argsort(-Y,axis=2,kind='stable'),axis=2)),(t,e,d)
            top=X==X.max(2,keepdims=True)
            for m,a in zip(*np.where(top.sum(2)>1)):ties.append([e,d,int(m),int(a),*map(int,np.flatnonzero(top[m,a]))])
            ranks.append(R.astype('u2'))
    p='input/'+t
    np.savez_compressed(p+'.npz',truth=T,ranks=ranks)
    data=dict(tag=t,eligible=len(F),paired=k,spare=spare,n=n,lists=32*n*7,dims=dims,max_error=diff,top_ties=ties,device=device.name,stats=stats)
    print(t,'enrolled',len(F),'k',k,'n',n,'top ties',len(ties),diff,flush=True)
    Path(p+'.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    import device
    try:
        for params in signals.gait(None):build(*params)
    finally:device.close()
