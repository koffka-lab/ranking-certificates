"""Decode strict pooled reversals, then build both complete desktop witnesses by direct assignment."""
import numpy as np, csv, json, math
from pathlib import Path
def main():
    rows=[];cases=[];diffs=[]
    for tag in ('gait','gazenear','gazelater','vrnear','vrlater'):
        meta=json.loads(Path('input/'+tag+'.json').read_bytes())
        k,s=meta['paired'],meta['spare']
        flags=np.load('calc/'+tag+'.npz')['flags']
        cut=8*k*s
        for b,f,shape in ((4,flags[:cut],(8,k,s)),(7,flags[cut:],(4,4,k,s,s))):
            F=np.unpackbits(f[:,None],axis=1)[:,:6].reshape(*shape,6)
            g=1 if b==4 else 2
            result=[tag,b,k]
            for col in [1,4,5]:
                c=np.nonzero(F[...,col]);person=c[g]
                result.extend([len(person),len(np.unique(person)),int(np.bincount(person,minlength=k).max())])
            rows.append(result)
            if tag!='gazenear' or b!=7:continue
            with np.load('input/gazenear.npz')as o:
                T=o['truth'];votes=o['ranks'].argmin(-1)
            def score(A):
                return sum((A[e].T if d else A[e])[np.arange(meta['n']),votes[2*e+d]].sum(1)for e,d in np.ndindex(16,2))
            before=score(T)
            for i,j,p,l,r in zip(*np.where(F[...,4])):
                # Decode this case only from the original binary maps, not the hit deltas.
                source=np.flatnonzero(T[0].any(1))[p]
                right=np.flatnonzero(T[j,source]).item()
                left=np.flatnonzero(T[i*4+j,:,right]).item()
                newL=np.flatnonzero(~T[i*4+j].any(1))[l]
                newR=np.flatnonzero(~T[i*4+j].any(0))[r]
                A=T.copy()
                for x in range(4):
                    A[4*i+x,[left,newL],:]=A[4*i+x,[newL,left],:]
                    A[4*x+j,:,[right,newR]]=A[4*x+j,:,[newR,right]]
                h=score(A);assert h[0]>h[1] and before[0]<before[1]
                idx=np.flatnonzero((T!=A).ravel());assert len(idx)==14;diffs.append(set(idx.tolist()))
                # Evenly divide labels, with three insertions and four deletions relative to T.
                use=np.r_[idx[T.flat[idx]][:4],idx[~T.flat[idx]][:3]]
                Y=T.copy();Y.flat[use]=~T.flat[use]
                assert (Y!=T).sum()==(Y!=A).sum()==7
                assert [(int((Y&~M).sum()),int((~Y&M).sum()))for M in [T,A]]==[(3,4),(3,4)]
                cases.append(dict(ordinal=int(p)+1,left=[int(i)+1,int(left)+1,int(newL)+1],
                                  right=[int(j)+1,int(right)+1,int(newR)+1],before=before.tolist(),after=h.tolist(),
                                  flat_flips_zero_based=use.tolist()))
    assert len(cases)==2
    common=sorted(diffs[0]&diffs[1]);print('Common',[(i,T.flat[i],np.unravel_index(i,T.shape))for i in common])
    assert common and all(T.flat[i]for i in common)
    cases=dict(shared_positive_flat_indices=common,examples=cases)
    with open('Concentration.csv','w',newline='')as file:
        w=csv.writer(file)
        w.writerow(['tag','radius','k']+[x+'_'+y for x in ['panel_reversal','pool_reversal','pool_leaders']for y in ['moves','people','max_moves_for_one_person']])
        w.writerows(rows)
    Path('Witness.json').write_text(json.dumps(cases,indent=2))
    print(cases)
if __name__=='__main__':main()
