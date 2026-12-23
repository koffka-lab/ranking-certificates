from pathlib import Path
import numpy as np,itertools,json
def build(name,F,ids,stats):
    import score,device
    rng=np.random.default_rng({'eye':274611,'walk':429161}[name])
    q=F[0].shape[1];h=6 if name=='eye'else 3
    O=rng.permutation(sorted(set(ids[0])&set(ids[1])))
    slots=[np.stack([rng.permutation(sorted(set(ids[b])-set(O[h*b:h*b+h])))for _ in range(q)])for b in range(2)]
    left,right=map(lambda t:t.shape[1],slots)
    T=[];ranks=[];delta=ties=lists=0
    for i,j in itertools.product(range(q),repeat=2):
        u,v=slots[0][i],slots[1][j]
        T.append(u[:,None]==v)
        U=np.vstack([F[b][[ids[b].index(z)for z in slots[b][s]],s]for b,s in enumerate((i,j))])
        A=device.mul(U,U.T);B=U@U.T;delta=max(delta,float(np.max(np.abs(A-B))))
        assert delta<1e-11
        for d,(a,b)in enumerate(zip(score.matrices(A.round(10),left),score.matrices(B.round(10),left),strict=True)):
            a,b=np.array(a,'f4'),np.array(b,'f4')
            rank=device.ranks(a.reshape(-1,a.shape[-1])).reshape(a.shape)
            assert np.array_equal(rank,1+np.argsort(np.argsort(-b,axis=2,kind='stable'),axis=2))
            ties+=int(((a==a.max(2,keepdims=True)).sum(2)>1).sum());lists+=a.shape[0]*a.shape[1]
            ranks.append(rank.astype('u1'))
    k=8 if name=='eye'else 5
    assert np.all(np.stack(T).sum((1,2))==k)
    p='input/'+name
    np.savez_compressed(p+'_ranks.npz',forward=ranks[::2],backward=ranks[1::2])
    np.savez_compressed(p+'_key.npz',truth=T)
    stats.update(device=device.name,lists=lists,max_diff=delta,top_ties=ties,q=q,left=left,right=right,k=k)
    print(name,stats,flush=True)
    Path(p+'.json').write_text(json.dumps(stats,indent=2))
