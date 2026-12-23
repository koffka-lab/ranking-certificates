from pathlib import Path
import itertools,numpy as np,json,csv,os,sys,collections
sys.path.insert(0,os.getcwd())
from overlays import tags
def data(name):
    with open(name+'.csv',newline='')as f:return [{k:int(v) if v.isdigit()else v for k,v in r.items()} for r in csv.DictReader(f)]
def agg(F):
    def total(k):return sum(f[k]for f in F)
    n=len(F)
    s=dict(n=n,multi=sum(r['worlds']>1 for r in F),conflict=sum(r['classes']>1 for r in F),merged=sum(1<r['classes']<r['worlds']for r in F),gap=sum(r['A']<r['B']for r in F))
    for k in ('initial','adaptive','prefix','A','B','boughtFaults','faults','signs','tied'):s[k]=total(k)
    for k in ['greedy','plural']:
        for j in ['Dif','Rev','Changed','Leader']:
            s[k+j]=total(k+j)
            s[k+j+'runs']=sum(x[k+j]>0 for x in F)
    s['wtl']=[sum(int(np.sign(r['prefix']-r['adaptive']))==v for r in F)for v in [1,0,-1]]
    s['per_roster']={}
    for key in ['greedyDif','pluralDif','greedyRev','greedyLeader','pluralLeader','gap','conflict','delta']:
        vv=[sum((r['prefix']-r['adaptive']if key=='delta'else r['A']<r['B']if key=='gap'else r['classes']>1 if key=='conflict'else int(r[key]>0))for r in F if r['tag']==t)for t in sorted(set(r['tag']for r in F))]
        if len(vv)==16:
            q=np.array(vv,dtype=float)/(n/16);ci=np.quantile(np.random.default_rng(5521).choice(q,(20000,16)).mean(1),[.025,.975])
            s['per_roster'][key]=[sum(i!=0 for i in vv),q.mean(),*ci]
    return s
if __name__=='__main__':
    D=data('Trials');B=data('Boundary');H=data('Hits');res={}
    for dataset in ('gait',):
        U=[v for v in H if v['tag'].startswith(dataset)];cols=list(H[0])[4:];F=np.array([[r[c]for c in cols]for r in U])
        i,j=np.triu_indices(7,1);tie=F[:,i]==F[:,j];k=sum(x['k']for x in U)
        res[dataset+'rec']=dict(hits=F.sum(0).tolist(),pp=(100*F.sum(0)/k).tolist(),den=k,tied=int(tie.sum()),panels=len(U),some=int(tie.any(1).sum()))
        L=[v for v in B if v['tag'].startswith(dataset)]
        res[dataset+'boundary']={k:[sum(v[k]for v in L),sum(v[k]>0 for v in L)] for k in list(L[0])[1:]}
        for design,mode in itertools.product(('ordinary','target'),('panel','pooled')):
            x=[v for v in D if v['tag'].startswith(dataset)and v['design']==design and v['mode']==mode]
            r=agg(x);res[dataset+design+mode]=r
            print(dataset,design,mode,[r[k]for k in ['n','multi','conflict','merged','gap','initial','A','B','adaptive','prefix','greedyDifruns','greedyRevruns','greedyLeaderruns','pluralDifruns','pluralRevruns','pluralLeaderruns']])
        print(res[dataset+'rec']);print(res[dataset+'boundary'])
    Path('Table.json').write_text(json.dumps(res,indent=2))
