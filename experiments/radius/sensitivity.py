import sys,os,json
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
from measure import tags
from enumerate_moves import read,calc
def run(t):
    data=json.load(open('input/'+t+'.json'))
    if not data['top_ties']:return
    T,N=read(t,True)
    H,C,X,G=calc(T,N)
    ref=np.array(json.load(open('calc/'+t+'.json'))['H'])
    i,j=np.triu_indices(7,1)
    def signs(x):return np.sign(x[...,i]-x[...,j])
    out=dict(tag=t,top=len(data['top_ties']),hit_changes=int((H!=ref).sum()),panel_changes=int((signs(H)!=signs(ref)).sum()),pooled_changes=int((signs(H.sum((0,1)))!=signs(ref.sum((0,1)))).sum()))
    out['summary']=[np.array([v[-7:]for v in G if len(v)==j]).sum(0).tolist()for j in [8,9]]
    Path('calc/'+t+'.tie').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]or tags:run(t)
