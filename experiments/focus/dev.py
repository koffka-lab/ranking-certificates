"""Engineering check on the older intake study. Does not read the new rosters."""
import sys,time,numpy as np,collections
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'blind'),str(D.parent/'pair')]
import seek,policy,rule
P=D.parent/'blind'
t=time.time()
for mode in ['pursue','scan','splitChase','burst','cross','parallel']:
 dev=np.zeros((3,65),int)
 for i in range(21):
  with np.load(P/f'logs{i:02d}.npz')as f:
   for c in (1,2,3):
    get=lambda s:f[f'{c}_{s}'];m=get('base');k=len(m)
    A=rule.candidates(m,k+4);pairs,C=policy.render_edges(m,A,k+4)
    import json
    key=json.loads((P/'Cases.json').read_bytes())[4*i+c]['key']
    order=get('order');pan=get('mask');flip=get('flip')[1];cut=np.arange(65)
    def read(col,j):
     z=order[col,j]
     return ((pan[z]>=cut)&C[col,key])^flip[col,z],z
    log,ok=seek.choose(k,65,C,read,mode)
    assert ok[:,key].all();dev[c-1]+=(ok.sum(1)==1)
 print(mode,dev.sum(),dev.sum(1),dev.sum(0)[::8],time.time()-t,flush=True)
