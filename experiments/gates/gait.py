"""Fixed original eligibility, then adult complete-case exclusion before any features or scores."""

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

from pathlib import Path
from collections import defaultdict
import os,csv,hashlib,json
from datetime import datetime
import numpy as np
def enroll(holdout_ids=None):
    root=_directory('GAIT_SOURCE')
    files={}
    for f in sorted(root.glob('113*.json')):
        a=json.loads(f.read_bytes());i,=a['files'];k=i['name'];v=root/k
        assert a['license']['name']=='CC0' and v.stat().st_size==i['size'] and hashlib.md5(v.read_bytes()).hexdigest()==i['computed_md5']
        files[k]=v
    assert len(files)==7
    visits=defaultdict(list);ages={}
    with files['GRF_metadata.csv'].open()as h:
        for r in csv.DictReader(h):
            if r['SPEED']!='2':continue
            a,b=int(r['SUBJECT_ID']),int(r['SESSION_ID'])
            dt=datetime.strptime(r['SESSION_DATE'],'%d.%m.%Y').date()
            visits[a].append((dt,b))
            age=r['AGE'].strip()
            assert (a,b)not in ages
            ages[a,b]=int(age) if age.isdecimal() else None
    U=[];T=None
    for k,f in sorted(files.items()):
        if 'metadata'in k:continue
        X=np.loadtxt(f,delimiter=',',skiprows=1);assert X.shape[1]==104
        i,j,l=X[:,:3].astype('i8').T
        order=np.lexsort((l,j,i));A=X[order,:3].astype('i8')
        if T is not None:assert np.array_equal(T,A)
        T=A
        U.append(X[order,3:])
    Z=np.stack(U,axis=1);assert len(T)==len(set(map(tuple,T)))
    rows=defaultdict(list)
    for e,(i,j,t) in enumerate(T):rows[int(i),int(j)].append(e)
    full={};hold={};excluded=[0,0];eligible=[0,0]
    for a,R in sorted(visits.items()):
        P=[z for z in R if len(rows[a,z[1]])>=8]
        if P and (len({d for d,b in P})>=2 or len({d for d,b in R})==1):
            b=0;u=min(P);v=max(P) if len({d for d,b in P})>=2 else u
        else:
            Q=[z for z in R if len(rows[a,z[1]])>=4]
            if len({d for d,b in Q})<2:continue
            b=1;u,v=min(Q),max(Q)
        if b==1 and holdout_ids is not None:holdout_ids.append(a)
        eligible[b]+=1
        if not all(ages[a,j] is not None and 18<=ages[a,j]<=120 for _,j in (u,v)):
            excluded[b]+=1;continue
        (full,hold)[b][a]=u,v
    assert not full.keys()&hold.keys()
    assert eligible==[1797,333] and excluded==[48,3],(eligible,excluded)
    def fetch(a,j,n):
        assert 18<=ages[a,j]<=120
        x=Z[rows[a,j][:n]];assert np.isfinite(x).all() and len(x)==n
        return x
    report={}
    for key,pool,ex in zip(['primary','holdout'],[full,hold],excluded):
        age=[ages[a,j]for a,L in pool.items()for _,j in set(L)]
        report[key]=dict(excluded_codes=ex,kept_codes=len(pool),eligible_sessions=len(age),below18=sum(x<18 for x in age),unknown=sum(x is None for x in age),minimum_age=min(age))
    Path('Age.json').write_text(json.dumps(report,indent=2))
    return full,hold,fetch
def gaitraw():
    full,hold,fetch=enroll()
    data={j:fetch(a,j,8)for a,L in full.items() for _,j in set(L)}
    assert len(data)==sum(len(set(L)) for L in full.values())
    return full,data
def load(root=None):
    full,hold,fetch=enroll()
    days=[(v[0]-u[0]).days for u,v in hold.values()]
    return {a:[fetch(a,j,4)for _,j in L]for a,L in hold.items()},dict(previous=len(full),overlap=0,days=np.percentile(days,[0,25,50,75,100]).tolist())

