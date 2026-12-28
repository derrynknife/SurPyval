import json,sys,numpy as np
L=lambda f:{str(d['k']):d for d in map(json.loads,open(f))}
a,b,h=L('mp/o_new.jl'),L('mp/o_old.jl'),L('mp/o_newH.jl')
def same(x,y): return ('err' in x)==('err' in y) and x.get('mx')==y.get('mx') and len(x.get('o')or[])==len(y.get('o')or[]) and all(np.allclose(p[0],q[0],rtol=1e-3) for p,q in zip(x.get('o')or[],y.get('o')or[]))
for nm,y in(('old',b),('no AVX-512',h)):
    k=[q for q in a if q in y]; print(nm,len(k),'time',sum(a[q]['t'] for q in k),sum(y[q]['t'] for q in k))
    for q in k:
        if not same(a[q],y[q]): print(' ',q,a[q]['nm'],a[q].get('mx'),a[q].get('err'),a[q].get('o'),'|',y[q].get('mx'),y[q].get('err'),y[q].get('o'))
print('answers',np.bincount([len(d.get('o')or[]) for d in a.values()]),'verified',sum(d.get('mx')=='verified' for d in a.values()),'slowest',max(d['t'] for d in a.values()))
