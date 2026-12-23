"""Verify the local bundle and regenerate four new results without modifying the working sources."""
from pathlib import Path
import os,sys,tempfile,shutil,json,hashlib,subprocess
root=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if (root/'Manifest.json').exists():
        inv=json.loads((root/'Manifest.json').read_bytes())
        for path,h in inv.items():
            p=(root/path).resolve()
            assert p.is_relative_to(root)and sha(p)==h,path
        print('PASS',len(inv),'objects verified',flush=True)
    subprocess.run([sys.executable,'-I','-B','certify.py'],cwd=root,check=True)
    evidence=root
    env=dict(os.environ,STUDY_HOME=str(evidence),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(dir=root)as td:
        u=Path(td)
        for name in ['boards','games','boundary','examples']:
            p=root/'checks'/(name+'.py')
            shutil.copy2(p,u/p.name)
            g=subprocess.run([sys.executable,'-I','-B',p.name],env=env,cwd=u,text=True,capture_output=True)
            if g.returncode:print(g.stderr);g.check_returncode()
            out=u/(name+'.json')
            assert json.loads(out.read_bytes())==json.loads(p.with_suffix('.json').read_bytes()),name
            print('PASS',name,'regenerated and compared',flush=True)
if __name__=='__main__':run()
