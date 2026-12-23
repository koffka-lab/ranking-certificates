"""CPU rescore only rosters with a top tie and record both nominations for sensitivity checks."""
import os,sys,json,numpy as np,itertools
from pathlib import Path
sys.path.insert(0,os.getcwd())
from measure import gaitraw,panels
import score,device
def work():
    H,X=gaitraw();result={}
    for t,F,S,k,gaps in panels('gait',H,X):
        if not json.load(open('input/gait.json'))['blocks'][t]['ties']:continue
        ties=[]
        with np.load('input/'+t+'_ranks.npz')as z:R=[z['left'],z['right']]
        for i,j in itertools.product(range(8),repeat=2):
            G=[]
            for u,v in zip(F[0][i],F[1][j]):
                Q=np.vstack([u,v]);G.append((Q@Q.T).round(10))
            n=len(F[0][i][0])
            for d,A in enumerate(score.matrices(G[0],n)):
                a=np.array(A+[(g[:n,n:].T if d else g[:n,n:]) for g in G[1:]],'f4')
                top=a==a.max(-1,keepdims=True);e=8*i+j
                for m,x in zip(*np.where(top.sum(-1)>1)):
                    slots=np.flatnonzero(top[m,x]);assert R[d][e,m,x,slots[0]]==1
                    ties.append([e,d,int(m),int(x),*map(int,slots)])
        result[t]=ties
    print(result);assert sum(map(len,result.values()))==sum(v['ties'] for v in json.load(open('input/gait.json'))['blocks'].values())
    Path('TieSlots.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    try:work()
    finally:device.close()
