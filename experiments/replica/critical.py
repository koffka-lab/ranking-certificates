"""Check greedy claims using physical panels and independent exhaustive traversal."""
from pathlib import Path
from collections import Counter
import json,itertools
def inspect(q,info):
    w=info['weights'];t=len(info['exact'])
    # Set of physical links lost to each threat, including identical copies via w.
    cell=range(q*q)
    view=[set(range(i*q,i*q+q))for i in range(q)]+[set(range(j,q*q,q))for j in range(q)]
    families=view+[view[x//q]|view[q+x%q]for x in cell]
    full={h for h,v in enumerate(w)if v}
    clean={h for h in full if not any(families[j]<families[h]for j in full)}
    assert all(set(info['exact'])&families[h]for h in full)
    def trim(seq):
        r=set(seq)
        for z in seq[::-1]:
            if all((r-{z})&families[h]for h in full):r.remove(z)
        assert len(r)>=t
        return sorted(r)
    def children(rem,mult):
        gain=[0]*len(cell)
        for h in rem:
            for a in families[h]:gain[a]+=w[h] if mult else 1
        return [a for a,g in enumerate(gain)if g==max(gain)]
    def take(rem,a):return {h for h in rem if a not in families[h]}
    def check(rem,mult,seq):
        for a in seq:
            assert rem and a in children(rem,mult)
            rem=take(rem,a)
        assert not rem and len(trim(seq))==t
        return seq,trim(seq)
    def search(rem,mult,path):
        if not rem:
            yield len(trim(path));return
        for a in children(rem,mult):yield from search(take(rem,a),mult,path+[a])
    d=dict(exact=t)
    if 'greedy_paths' not in info:
        assert min(map(len,info['paths'][:4]))==t
        return d
    for mult,(path,nodes)in enumerate(info['greedy_paths']):
        if path is not None:
            d['tie']=check(full,mult,path)
            return d
        dist=Counter(search(full,mult,[]))
        assert min(dist)>t
        d['unreduced'+str(mult)]=dict(dist)
    assert 'unreduced1' in d
    for mult,(path,nodes) in enumerate(info.get('reduced_paths',[])):
        if path is not None:
            d['repair']=check(clean,mult,path)
            return d
    # Reconstruct an ordinary maximizing path before deletion for any other repair.
    for back,mult in itertools.product((0,1),repeat=2):
        r=clean;seq=[]
        while r:
            a=children(r,mult)[-back];seq.append(a);r=take(r,a)
        if len(trim(seq))==t:
            d['repair']=check(clean,mult,seq)
            return d
    raise AssertionError('No repair')
out={}
for p in sorted(Path('calc').glob('*.json')):
    for label,info in json.loads(p.read_bytes())['gaps'].items():
        q,s,tie,j,u=map(int,label.split('_'))
        if not tie:out[p.stem+'_'+label]=inspect(q,info)
critical={k:r for k,r in out.items() if 'unreduced1'in r}
print(len(out),len(critical),critical)
Path('Critical.json').write_text(json.dumps(out,indent=2))
