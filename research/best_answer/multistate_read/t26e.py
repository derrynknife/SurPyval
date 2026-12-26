import json,numpy as np,surpyval as sp,collections
from surpyval.univariate.competing_risks import _alone as A
C=collections.Counter()
for r in map(json.loads,open('t26_mst.jsonl')):
    if r['mine'] or r['r'][0]!='NoFiniteMaximumError': continue
    x=np.array(r['x'],float);c=np.array(r['c']);e=np.array(r['e'],dtype=object);n=np.ones(len(c));D=[getattr(sp,r['d'][k]) for k in 'ab']; t=None
    a=A.together(D,['a','b'],x,c,n,e,t); b=A.in_the_last_window(D,['a','b'],x,c,n,e,t); p=[k for k,d in zip('ab',D) if A.proven_none(d,A.seen_by(k,['a','b'],float(d.support[0]),x,c,n,e,t),float(d.support[0]))]
    C[a,b,tuple(p)]+=1
    if b and not a and not p: print(r['d'],r['x'],r['c'],r['e'])
print(C)
