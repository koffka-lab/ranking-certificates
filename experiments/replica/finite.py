"""Exhaustive unmarked four-view graphs, and a direct nomination construction for a worst case."""
import sys,os,itertools,json,collections
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd());import choose,events
def experiment():
    counts=collections.Counter();first={}
    q=4
    for raw in sorted(range(1<<16),key=lambda u:(u.bit_count(),u)):
        g=raw<<8;t=len(choose.exact(q,g))
        assert t==choose.complement(q,g)[0]
        a=choose.plain(q,g,False);b=choose.plain(q,g,True)
        if len(a)>t:
            counts['primary']+=1;first.setdefault('primary',raw)
            if len(b)>t:
                counts['both']+=1;first.setdefault('both',raw)
                p,n=choose.anytie(q,g,None,t)
                if p is None:
                    counts['all_ties']+=1;first.setdefault('all_ties',raw)
    out={}
    for name,raw in first.items():
        e=list(choose.bits(raw))
        P=np.zeros((32,7,3),'i2');U=np.zeros((8,1),'i2')
        for h in e:P[2*h,0,1]=1;P[2*h,1:,1]=2
        H,W=events.classify(U,P)
        assert np.array_equal(events.independently(U,P,0)[1],W[:,0])
        w=W[:,0,0].tolist()
        assert w==[0]*8+[2*int(i in e)for i in range(16)]
        costs,proof=choose.evaluate(q,w)
        out[name]=[e,costs,proof]
    v=dict(masks=65536,counts=dict(counts),examples=out)
    print(dict(counts),first)
    Path('Pure.json').write_text(json.dumps(v,indent=2))
if __name__=='__main__':experiment()
