"""Sensitivity to reversing top ties. Keep all fault boards fixed. Recompute priorities and both audits."""
from pathlib import Path
import sys,os,numpy as np,shutil,tempfile,json
sys.path.insert(0,os.getcwd())
import simulate,audit,check,boundary
def run():
    root=Path.cwd();results={}
    for tag,items in audit.load('TieSlots.json').items():
        original=audit.load('proof/'+tag+'.json')
        with tempfile.TemporaryDirectory(dir=root)as folder:
            path=Path(folder)
            (path/'input').mkdir();(path/'proof').mkdir()
            for suffix in ['_plans.json','_key.npz']:shutil.copy2('input/'+tag+suffix,path/'input')
            f='input/'+tag+'_ranks.npz'
            with np.load(f)as z:R=[z['left'],z['right']]
            for e,d,m,x,u,v in items:
                r=R[d][e,m,x];assert r[u]==1 and r[v]==2;r[u],r[v]=2,1
            np.savez_compressed(path/f,left=R[0],right=R[1])
            os.chdir(folder)
            try:
                audit.execute(tag,simulate.replies)
                rr,h=check.check(tag)
                alt=audit.load('proof/'+tag+'.json')
                result=dict(runs=len(alt),differentInitialCosts=sum(p['initial']!=q['initial']for p,q in zip(original,alt)),lists=sum(p['W']!=q['W']for p,q in zip(original,alt)))
                for md in ['panel','pooled']:
                    result[md]={k:sum(p[md][k]!=q[md][k] for p,q in zip(original,alt))for k in ['g','A','B','adaptive','prefix']}
                result['boundary']=boundary.inspect(tag)[0]
                results[tag]=result
            finally:os.chdir(root)
    print(results);Path('Alternate.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
