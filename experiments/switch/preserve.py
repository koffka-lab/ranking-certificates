"""Check the post hoc implementation directly on every unchanged and replacement history."""
from pathlib import Path
import numpy as np,sys,json,concurrent.futures
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'pair'),str(D.parent/'blind')]
import rule,policy,refine
def one(i):
 nrows=nbits=controls=0
 for j,k in enumerate((12,11)):
  for r in range(i,1+8*k,4):
   with np.load(D/f't{j}_{r:03d}.npz')as f:
    assert f['typ']<3
    key=int(f['key']);m=f['m'].astype(int);A=rule.candidates(m,k+4)
    pairs,C=policy.render_edges(m,A,k+4)
    panel,order,flip=f['panel'],f['order'],f['flip'];ix=np.arange(195)
    def read(c,t):
     z=order[c,t];return ((panel[z]>=ix%65)&C[c,key])^flip[ix//65,c,z],z
    log,ok=refine.choose(k,195,C,read)
    assert np.array_equal(log,f['splitChase']) and ok[:,key].all()
    if r:nrows+=195;nbits+=log.shape[0]*log.shape[1]
    else:controls+=195
 return nrows,nbits,controls
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(4)as pool:counts=np.array(list(pool.map(one,range(4)))).sum(0).tolist()
 assert counts==[35880,10244520,390]
 print('PASS unchanged refined replacement transcripts',counts)
