import sys,os,numpy as np,collections,json
sys.path.insert(0,os.getcwd())
from pathlib import Path
from verify23 import readcsv
def summarize(rows):
    n=len(rows)
    s={k:sum(x[k]for x in rows)for k in ['initial','v0','A','B','adaptive','prefix','v_adaptive','v_prefix']}
    s.update(n=n,multi=sum(x['worlds']>1 for x in rows),conflict=sum(x['outputs']>1 for x in rows),
      merged=sum(x['worlds']>x['outputs']>1 for x in rows),gap=sum(x['A']<x['B'] for x in rows),
      old=sum(x['unclipped']!=x['A']for x in rows))
    s['votes_delta']=s['v_prefix']-s['v_adaptive']
    s['win_equal_loss']=[sum(np.sign(x['v_prefix']-x['v_adaptive'])==d for x in rows).item() for d in [1,0,-1]]
    if len(set(x['stream']for x in rows))>1:
        D=np.array([x['v_prefix']-x['v_adaptive']for x in rows]).reshape(-1,4).mean(1)
        assert len(D)==len(set(x['stream']for x in rows))
        s['vote_diff']=D.mean();s['ci']=np.quantile(np.random.default_rng(23169).choice(D,(20000,len(D))).mean(1),[.025,.975]).tolist()
    return s
if __name__=='__main__':
    D=readcsv('Trials.csv');P=readcsv('Projections.csv')
    output={}
    for n,q in [('walk',8),('eye',8),('eye',22)]:
        for b in [True,False]:
            F=[x for x in D if x['tag']==n and x['q']==q and (x['law']in ['spread','one','replace','linked'])==b]
            print(n,q,b,len(F),summarize(F));output[n+str(q)+('base'if b else 'stress')]=summarize(F)
    output['panels']=dict(n=len(P),double=sum(x['double_pair']for x in P),conflict=sum(x['outputs']>1 for x in P),merged=sum(1<x['outputs']<4 for x in P),
          gap=sum(x['A']<x['B']for x in P),old=sum(x['A']!=x['unclipped']for x in P))
    print(output['panels'])
    output['breakdown']=[[*k,v]for k,v in sorted(collections.Counter((x['outputs'],x['double_pair'],x['A'],x['B'],x['unclipped']) for x in P).items())]
    print(output['breakdown'])
    Path('Table.json').write_text(json.dumps(output,indent=2))
