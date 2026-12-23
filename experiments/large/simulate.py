"""Reference board and forced errors used only by simulator. Audit receives a callback object."""
import os,sys,numpy as np,json
from pathlib import Path
sys.path.insert(0,os.getcwd())
import audit,engine,overlays
def replies(tag):
    T=np.load('input/'+tag+'_key.npz')['truth']
    for r in audit.load('input/'+tag+'_plans.json')['jobs']:
        Y=T.copy()
        for e,x,y,b in r['force']:Y[e,x,y]=b
        yield engine.Paid(Y)
def build(tag):
    overlays.generate(tag)
    audit.execute(tag,replies)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3)as jobs:list(jobs.map(build,sys.argv[1:]or overlays.tags()))
