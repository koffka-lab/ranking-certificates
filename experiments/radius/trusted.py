"""Post hoc, exact reference-positive authentication costs. No raw data or inference."""
import numpy as np, csv, json, itertools
from pathlib import Path
from functools import lru_cache
# Ordered by test size. This second solver literally tests every set of at most four links.
def sets():
    for size in range(5):
        for seq in itertools.combinations(range(16),size):
            yield size,sum(1<<e for e in seq)
choices=list(sets())
@lru_cache(None)
def brute(required):
    for cost,mask in choices:
        if all(mask&m for m in required):return cost
    raise AssertionError(required)
@lru_cache(None)
def solve(single,pairs):
    # Each trusted link names a left and right endpoint for one person.
    left={i for i in single if i<4}
    right={i-4 for i in single if i>=4}
    best=5;record=None
    for mask in range(16):
        L={i for i in range(4)if mask>>i&1}
        if not left<=L:continue
        R=right|{e%4 for e in pairs if e//4 not in L}
        c=max(len(L),len(R))
        if c<best:
            best=c;record=[4*i+j for i,j in itertools.zip_longest(sorted(L),sorted(R),fillvalue=0)]
    # Independent search on sets of actual deleted reference positives.
    affected=[sum(1<<e for e in range(16)if i==e//4 or i==4+e%4)for i in range(8)]
    deleted=[affected[i]for i in single]+[affected[e//4]|affected[4+e%4]for e in pairs]
    assert len(set(record))==best==brute(tuple(deleted))
    assert all(any((d>>x)&1 for x in record)for d in deleted)
    return record
def main(tags=None,report=True):
    rows=[];evidence={}
    for tag in tags or ['gait','gazenear','gazelater','vrnear','vrlater']:
        meta=json.loads(Path('input/'+tag+'.json').read_bytes())
        k,s=meta['paired'],meta['spare']
        flags=np.load('calc/'+tag+'.npz')['flags']
        F=np.unpackbits(flags[:,None],axis=1)[:,:6]
        A=F[:8*k*s].reshape(8,k,s,6).any(2)
        B=F[8*k*s:].reshape(16,k,s*s,6).any(2)
        for radius in [4,7]:
            cols=[]
            for j in range(6):
                records={}
                for person in range(k):
                    a=tuple(np.flatnonzero(A[:,person,j]).tolist())
                    b=tuple(np.flatnonzero(B[:,person,j]).tolist())if radius==7 else ()
                    record=solve(a,b)
                    if record:records[person]=record
                evidence[tag+'_'+str(radius)+'_'+str(j)]=records
                cols.append(sum(map(len,records.values())))
            rows.append([tag,radius,k,16*k,*cols])
    if not report:return rows
    Path('TrustedSets.json').write_text(json.dumps(evidence,separators=(',',':')))
    with open('Trusted.csv','w',newline='')as o:
        w=csv.writer(o)
        w.writerow(['tag','budget','k','positives','panel_order','panel_strict','panel_lead','pool_order','pool_strict','pool_lead'])
        w.writerows(rows)
    print('Verified',len(rows)*6,'costs. Distinct sets of constraints',solve.cache_info().misses)
if __name__=='__main__':main()
