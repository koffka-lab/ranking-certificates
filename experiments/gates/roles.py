"""Compare design roles without emitting source keys."""
import os,sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,os.getcwd())
from gait import enroll
all_codes=[]
_,adult,_=enroll(all_codes)
def roles(pool,k):
    p=np.random.default_rng(75013).permutation(sorted(pool))
    return {i: (0 if j<k else 1 if j<k+16 else 2) for j,i in enumerate(p)if i in adult}
a=roles(adult,298);b=roles(all_codes,301)
t=np.zeros((3,3),int)
for i in a:t[b[i],a[i]]+=1
assert t.sum(0).tolist()==t.sum(1).tolist()==[298,16,16]
r=dict(original_rows_rebuilt_columns=t.tolist(),reassigned=int(t.sum()-t.trace()),same_returners=int(t[0,0]))
print(r);Path('RoleAudit.json').write_text(json.dumps(r,indent=2))

