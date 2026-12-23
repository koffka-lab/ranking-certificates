from pathlib import Path
import sys,os,subprocess,concurrent.futures
D=Path(__file__).resolve().parent
def launch(out,n=6):
 def one(i):
  subprocess.run([sys.executable,'-I','-B',str(D/'trial.py'),str(out),str(i),str(n)],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
 with concurrent.futures.ThreadPoolExecutor(n)as ex:list(ex.map(one,range(n)))
if __name__=='__main__':
 assert not list(D.glob('t?_*.npz'))
 launch(D)
