"""Run from the extracted bundle. Check the archived post hoc comparator and sensitivity results."""
from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parent
assert __debug__
for script,record in [(root/'Review.py','Results.txt'),(root.parent/'ThresholdReplay.py','SensitivityReplay.txt')]:
    result=subprocess.run([sys.executable,'-I','-B',str(script)],cwd=root.parent,text=True,capture_output=True)
    if result.returncode:
        print(result.stderr)
        result.check_returncode()
    saved=(root/record).read_text(encoding='utf-8-sig').strip()
    assert result.stdout.strip()==saved,record
    print(result.stdout.strip())
    print('PASS regenerated '+record,flush=True)
