"""Regenerate audit results from private shuffled inputs in an isolated temporary tree."""
import tempfile,os,sys,subprocess,json,shutil,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(d,steps):
    for cmd in steps:
        q=subprocess.run([sys.executable,'-B','-I',*cmd.split()],env=env,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if q.returncode:print(q.stdout[-1400:]);q.check_returncode()
        print(d.name,cmd,'completed',flush=True)
def equal(p,q):
    if p.suffix=='.npz':
        with np.load(p)as a,np.load(q)as b:assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k])for k in a.files),p
    elif p.suffix in ('.json','.negative','.proof','.verified','.tie','.eight'):
        assert json.loads(p.read_bytes())==json.loads(q.read_bytes()),p
    elif p.suffix=='.seal' or p.name=='Seal.json':
        for v in [p,q]:
            for k,h in json.loads(v.read_bytes()).items():assert hashlib.sha256((v.parent.parent/k).read_bytes()).hexdigest()==h
    elif (not q.exists() and q.parent.name=='replica'
          and q.name in {'gapcost.tex','gapout.tex'}):
        # The editorial evidence package omits manuscript fragments.
        # These are LF-normalized hashes of the two original aggregate tables.
        expected = {
            'gapcost.tex':'5bd7b419ba6d0de29905df4be2a86831935a9a20aba2506514affd0c4e0a3930',
            'gapout.tex':'bfd135a8fe92c29938d9d9cc3d1e02f16ed0e182712aaa15a01d41b04d8d9449',
        }
        actual=hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        assert actual==expected[q.name],p
    else:assert p.read_bytes()==q.read_bytes(),p
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    with tempfile.TemporaryDirectory(dir=root)as td:
        base=Path(td)
        for group in ['small','large','anchor','radius','replica']:
            src=root/group;d=base/group
            (d/'input').mkdir(parents=True);(d/'proof'if group in ['small','large']else d/'calc').mkdir()
            for p in src.glob('*.py'):shutil.copy2(p,d/p.name)
            for p in (src/'input').glob('*'):
                if p.name.endswith(('_draws.npz','_targets.json','_plans.json')):continue
                shutil.copy2(p,d/'input'/p.name)
        for p in ['small/Lock.json','large/TieSlots.json','radius/StableCosts.json']:shutil.copy2(root/p,base/p)
        def eye():
            run(base/'radius',['enumerate_moves.py gait gazenear gazelater vrnear vrlater stable','verify.py gait gazenear gazelater vrnear vrlater stable','sensitivity.py','geometry.py','check8.py','tables.py','tieverify.py','witness.py','trusted.py'])
            run(base/'anchor',['previous.py','stable_check.py'])
        with concurrent.futures.ThreadPoolExecutor(3)as ex:
            jobs=[ex.submit(eye)]
            for group,steps in [('large','simulate check boundary alternate tables'),('small','review challenges experiment verify23 summarize orders23'),('replica','batch tables critical screen')]:
                jobs.append(ex.submit(run,base/group,[x+'.py'for x in steps.split()]))
            jobs.append(ex.submit(run,base/'anchor',['audit.py C2 C36','greedy.py']))
            for job in jobs:job.result()
        n=0
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.suffix=='.py':continue
            if p.parent.name=='input'and not p.name.endswith(('_draws.npz','_targets.json','_plans.json')):continue
            if p.name in ('Lock.json','TieSlots.json','StableCosts.json'):continue
            equal(p,root/p.relative_to(base));n+=1
        print("PASS",n,"regenerated audit objects compared",flush=True)
if __name__=='__main__':main()
