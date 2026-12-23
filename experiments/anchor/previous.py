"""Reproduce the earlier 60 primary minima from archived raw nominations without importing its solver."""
from pathlib import Path
import numpy as np,csv,io,json,sys,os,zipfile
sys.path.insert(0,os.getcwd())
import moves,minimum,extra,negative,audit
def replay():
    z=type('Current',(),dict(read=lambda path: (Path('../radius')/path).read_bytes()))
    old=list(csv.reader(z.read('Trusted.csv').decode().splitlines()))[1:]
    checked=0;new=[];summ=[]
    for tag in ('gait','gazenear','gazelater','vrnear','vrlater'):
        with np.load(io.BytesIO(z.read('input/'+tag+'.npz')))as data:
            truth=data['truth'];P=(data['ranks'].argmin(-1)).reshape(16,2,7,-1)
        n=P.shape[-1];a,b=np.nonzero(truth[0]);k=len(a)
        U=np.array([truth[4*i,:,b].argmax(-1)for i in range(4)]+[truth[j,a,:].argmax(-1)for j in range(4)])
        for e in range(16):assert truth[e,U[e//4],U[4+e%4]].sum()==truth[e].sum()==k
        S=np.array([np.setdiff1d(np.arange(n),v)for v in U])
        H,A,B=moves.primary(U,P,S)
        vals,_,_=minimum.audit(U,S,A,B)
        for b,result in zip([4,7],vals):new.append([tag,*map(str,[b,k,16*k,*result])])
        archived=np.load(io.BytesIO(z.read('calc/'+tag+'.npz')))['flags']
        flags=np.concatenate((A.ravel(),B.ravel()))
        assert len(archived)==len(flags)
        for bit in range(6):assert np.array_equal(flags>>bit&1,archived>>(7-bit)&1)
        ext=extra.additions(H,S,P)
        neg=negative.evaluate(P,H,S)
        assert [bool(v['upper'])for v in neg]==[ext['panel'][0],ext['panel'][2]]
        for j,d in ext['examples'].items():
            proof=audit.scenario(U,S,P,H,d['spare_indices'],8)
            assert proof['events'][j+3]
            d['reply_flips']=proof['reply_flips']
        for j,a in zip([0,2],neg):
            if a['pack']:
                witness=audit.scenario(U,S,P,H,a['pack'][0],8)
                assert witness['events'][j]
                a['witness']=witness
        summ.append([tag,len(archived),vals,ext,neg]);checked+=len(archived)
        print(tag,ext['panel'],ext['pooled'],[[o['lower'],o['upper']]for o in neg],flush=True)
    assert new==old
    print('PASS earlier minima',len(new)*6,checked)
    return dict(checks=checked,rows=summ)
if __name__=='__main__':Path('Previous.json').write_text(json.dumps(replay(),indent=2))
