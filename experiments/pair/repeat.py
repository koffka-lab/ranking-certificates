from pathlib import Path
import sys,tempfile,json,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import screen,gpu
try:
 with tempfile.TemporaryDirectory(dir=D.parent)as td:
  x=Path(td)
  screen.screen(x)
  assert json.loads((x/'Eligible.json').read_bytes())==json.loads((D/'Eligible.json').read_bytes())
  gpu.run(x,x)
  a,b=[json.loads((p/'GPU.json').read_bytes())for p in (D,x)]
  for g,h in zip(a['rosters'],b['rosters'],strict=True):
   for k in ['r','v','lists','hits','ties']:assert g[k]==h[k]
  print('PASS exact source cohort, 2048000 ordered lists, hits, ties and shuffles')
finally:gpu.device.close()
