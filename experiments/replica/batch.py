"""Compute paired costs in parallel as nominations become available."""
from pathlib import Path
import os,sys,concurrent.futures as cf,time,json
sys.path.insert(0,os.getcwd());import judge
def batch():
    root=Path('input')
    while not (root/'Enrollment.json').exists():time.sleep(2)
    d=json.loads((root/'Enrollment.json').read_bytes())
    waiting={tag+str(i+1).zfill(3)for tag in ('A','B')for i in range(d[tag]['rosters'])}
    with cf.ProcessPoolExecutor(5)as pool:
        tasks={}
        while waiting:
            for tag in sorted(waiting.copy()):
                if (root/(tag+'.json')).is_file():
                    tasks[tag]=pool.submit(judge.run,tag);waiting.remove(tag)
            for f in tasks.values():
                if f.done():f.result()
            if waiting:time.sleep(2)
        for f in tasks.values():f.result()
    print('PASS audited',len(tasks),flush=True)
if __name__=='__main__':batch()
