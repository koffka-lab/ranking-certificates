
def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

from pathlib import Path
import hashlib,json,tempfile,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def run():
 import measure,device
 try:
  with tempfile.TemporaryDirectory(dir=D.parent)as tmp:
   p=Path(tmp)
   if '--source'in sys.argv:
    import screen
    screen.screen(p)
    assert json.loads((p/'Cohort.json').read_bytes())==json.loads((D/'Cohort.json').read_bytes())
    data=p/'eligible.npz'
   else:
    data=_directory('STUDY_SCRATCH')/'eligible.npz'
   measure.run(data,p)
   for a,b in zip(*[json.loads((g/'Scores.json').read_bytes())['boards']for g in (p,D)],strict=True):
    for key in ('r','v','hits','ties','lists'):assert a[key]==b[key]
   print('PASS GPU replay, 78 rosters, 1003520 lists, 5 systems, all orders, hits and tie counts')
 finally:device.close()
if __name__=='__main__':run()
