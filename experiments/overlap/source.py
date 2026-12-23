import sys,json,subprocess,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import gait,ecg
with tempfile.TemporaryDirectory(dir=D.parent)as t:
 p=Path(t)
 gait.screen(p);ecg.screen(p)
 for name in ['Gait.json','ECG.json']:assert json.loads((p/name).read_bytes())==json.loads((D/name).read_bytes())
 import importlib.util
 s=importlib.util.spec_from_file_location("measure_check",D/'measure.py')
 a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
 try:a.run(p,p)
 finally:a.device.close()
 m,n=[json.loads((f/'Measured.json').read_bytes())for f in [p,D]]
 for r,v in zip(m['rosters'],n['rosters'],strict=True):
  for k in ['hits','ties','r','v','t','lists','collisions']:assert r[k]==v[k]
 import extend,numpy as np
 extend.run(p,p)
 for i in range(67):
  with np.load(p/('e%02d.npz'%i))as c,np.load(D/('e%02d.npz'%i))as b:
   for key in b.files:assert np.array_equal(c[key],b[key])
 print('PASS 67 roster inputs, GPU ranks, CPU agreement, boundary tables and hits')
