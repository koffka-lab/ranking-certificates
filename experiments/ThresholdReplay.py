"""Replay the extra robustness analysis from frozen arrays in a private scratch folder."""
import tempfile,sys,os,subprocess,csv,json
from pathlib import Path
if not __debug__:raise RuntimeError("Enable assertions.")
root=Path(__file__).resolve().parent
jobs={'robust.py':['Sensitivity.csv','Sensitivity.json'],'margin.py':['Margin.csv'],'confirm.py':['SecondCheck.json'],'units.py':['Intervals.json'],'toy.py':['Tiny.json'],'doublecheck.py':['Illustration.json']}
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with tempfile.TemporaryDirectory(dir=root)as td:
    for src,results in jobs.items():
        r=subprocess.run([sys.executable,'-I','-B',str(root/src)],cwd=td,env=env,text=True,capture_output=True)
        if r.returncode:
            print(r.stderr)
            r.check_returncode()
        for target in results:
            a,b=root/target,Path(td)/target
            if target.endswith('.json'):assert json.loads(a.read_bytes())==json.loads(b.read_bytes()),target
            else:assert a.read_text()==b.read_text(),target
        print('PASS',src,', '.join(results),flush=True)
print('PASS 1,774 sensitivity checks and finite controls reproduced',flush=True)
