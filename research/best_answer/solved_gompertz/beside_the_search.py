import sys,time,warnings
import numpy as np, surpyval as s
from surpyval.univariate.parametric.fitters import solved_peaks as P, _one_curve as C
from surpyval.tests.univariate.parametric.test_solve import by_chance
warnings.simplefilter('ignore')
a,b=map(int,sys.argv[1:3])
from collections import Counter
cnt=Counter(); worst=0
for seed in range(a,b):
    try: d=s.SurpyvalData(**by_chance(seed))
    except ValueError: cnt['data']+=1; continue
    t=time.time(); m=None
    try: m=s.Gompertz.fit(d)
    except ValueError as e: cnt['plain refused']+=1
    t1=time.time()-t; t=time.time()
    f=P.solve(s.Gompertz,d); t2=time.time()-t
    if f is None: cnt['none','refused' if m is None else m.maximum]+=1; continue
    cnt['ended' if f.ended else f.why,f.exists, 'refused' if m is None else m.maximum]+=1
    if t2>3: print(seed,'time',t2,f.work)
    if not f.ended: print(seed,f.why,f.gap,f.work)
    if m is not None:
        pl=-m._neg_ll; H=f.best[0].log_likelihood if f.exists else f.limit
        if pl>H+f.gap+1e-9*(1+abs(H)): print(seed,'PLAIN ABOVE',pl,H,f.gap,m.params)
        if f.exists:
            if m.maximum=='verified' and abs(pl-H)>1e-6*(1+abs(H)): print(seed,'verified differs',pl,H, m.params,f.best[0].params)
            if m.maximum in('no finite maximum',): print(seed,'exists but plain says none',H,pl)
            cu=P.solvable(s.Gompertz,d); V=P.covariance_at(cu,f.best[0].b); W=m.covariance()
            if m.maximum=='verified' and np.max(np.abs(V-W)/np.sqrt(np.outer(np.diag(V),np.diag(V))))>1e-2: print(seed,'cov',V.ravel(),W.ravel())
            cnt['b<0' if f.best[0].b<0 else 'b>=0']+=1
        elif m.maximum=='verified': print(seed,'plain verified, none here',pl,f.limit)
for k,v in cnt.items(): print(k,v)
