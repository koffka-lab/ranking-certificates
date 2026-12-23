"""Post hoc matched panel-size rerun. Draw by seed before scoring. No search over subsamples."""
import os,sys,json,hashlib,itertools,zipfile,io,re
from pathlib import Path
import numpy as np
sys.path[:0]=[os.getcwd(),str(Path.cwd().parent/'gates'),str(Path.cwd().parent/'radius')]
import gait, eyes, signals, builder
from signals import unit
def walking():
    H,X=gait.gaitraw()
    paired=sorted(i for i,(a,b) in H.items() if a[0]!=b[0])
    single=sorted(set(H)-set(paired))
    rng=np.random.default_rng(128901)
    chosen=list(rng.permutation(paired)[:11]);extra=list(rng.permutation(single)[:2])
    ids=[chosen+extra,chosen]
    F=[np.array([[signals.temporal(w,True)[0]for w in X[H[i][j][1]]]for i in ids[j]])for j in (0,1)]
    assert [z.shape for z in F]==[(13,8,606),(11,8,606)]
    return F,ids,dict(subjects=13,paired=11,ndim=606,segments=192)
def gaze():
    valid,stats=eyes.check("gaze")
    candidates=sorted({i for r,i in valid if r==2 and (1,i)in valid})
    order=np.random.default_rng(128902).permutation(candidates)
    chosen=[];bad=0;X=[];raw=set()
    with zipfile.ZipFile(eyes.root/'gaze.zip')as z:
        for i in order:
            pair=[]
            for r in [1,2]:
                assert (r,i) in valid
                with zipfile.ZipFile(io.BytesIO(z.read('Round_%d/Subject_%d%03d.zip'%(r,r,i))))as zz:
                    name,=[n for n in zz.namelist() if re.search('S_%d%03d_S1_(?:5_)?RAN.csv$'%(r,i),n,re.I)]
                    data=zz.read(name)
                    h=hashlib.sha256(data).digest();assert h not in raw;raw.add(h)
                t=signals.gaze_features(data,True)
                if t is None:break
                pair.append([f[0]for f in t[0]])
            if len(pair)!=2:bad+=1;continue
            chosen.append(i);X.append(pair)
            if len(chosen)==20:break
    F=np.array(X).transpose(1,0,2,3)
    assert F.shape==(2,20,22,210) and np.isfinite(F).all()
    return F,[chosen,chosen],dict(subjects=20,paired=20,ndim=210,segments=880,rejected_before_filling=bad)
if __name__=='__main__':
    import device
    try:
        builder.build("walk",*walking())
        builder.build("eye",*gaze())
    finally:device.close()

