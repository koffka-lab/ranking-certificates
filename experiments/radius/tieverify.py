"""Check the alternate ranking rule with both implementations in a temporary workspace."""
from pathlib import Path
import os,sys,tempfile,shutil,json
import numpy as np
sys.path.insert(0,os.getcwd())
from enumerate_moves import read,run
from verify import validate
import trusted
from measure import tags
def work():
    root=Path.cwd();out={}
    for t in tags:
        p=root/'calc'/(t+'.tie')
        if not p.exists():continue
        alt=json.load(p.open())
        T,V=read(t,True)
        with tempfile.TemporaryDirectory(dir=root)as tmp:
            d=Path(tmp);(d/'input').mkdir();(d/'calc').mkdir()
            shutil.copy2(root/'input'/(t+'.json'),d/'input')
            np.savez(d/'input'/(t+'.npz'),truth=T,ranks=V)
            try:
                os.chdir(d)
                run(t);validate(t)
                v=json.loads(Path('calc/'+t+'.verified').read_bytes())
                assert [x[1:]for x in v['summary']]==alt['summary']
                v['trusted']=trusted.main([t],False)
                out[t]=v
            finally:os.chdir(root)
    Path('TieVerified.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':work()
