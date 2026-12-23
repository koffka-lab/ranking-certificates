import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;P=D.parent/'focus'
sys.path[:0]=[str(D),str(D.parent/'blind'),str(D.parent/'pair')]
import compact,route,policy,rule
for mode in sys.argv[1:]or['prefix','plain','soft','survey','cluster','early']:
 res=np.zeros((3,3,65),'i4')
 for i in range(11):
  records=json.loads((P/f'case{i:02d}.json').read_bytes())
  with np.load(P/f'log{i:02d}.npz')as f:
   for rep in range(2):
    for c in [1,2,3]:
     get=lambda s:f[f'{rep}_{c}_{s}'];m=get('base');k=len(m);key=records[4*rep+c]['key']
     A=rule.candidates(m,k+4);pairs,C=policy.render_edges(m,A,k+4)
     order=get('order');pan=get('panel');flip=get('flip')[0];cut=np.arange(65)
     def read(col,j):
      z=order[col,j]
      return ((pan[z]>=cut)&C[col,key])^flip[col,z],z
     if mode in ('cluster','early'):
      def partial(i,col,j):
       z=order[col,j];return ((pan[z]>=cut[i])&C[col,key])^flip[col,z],z
      log,ok,saved=compact.choose(k,65,C,partial,mode)
     else:log,ok=route.choose(k,65,C,read,mode)
     assert ok[:,key].all();res[0,c-1]+=(ok.sum(1)==1)
     for t,name in enumerate(['splitChase','burst'],1):
      log=get(name)[:65];p,z,v=log.transpose(2,0,1)
      ok=(v[:,:,None]*~C[p]).sum(1)<=7
      assert ok[:,key].all();res[t,c-1]+=(ok.sum(1)==1)
      if mode in ('cluster','early')and t==1:assert (res[0,c-1]>=res[1,c-1]).all()
 print(mode,res.sum(2).tolist(),'half',res[:,:,32].tolist(),flush=True)
