import numpy as np, sys, time, warnings, collections
import surpyval as sp
from surpyval.utils import xcnt_to_xrd
from surpyval.univariate.nonparametric.fleming_harrington import fleming_harrington
from surpyval.univariate.nonparametric.turnbull import turnbull
from surpyval.univariate.parametric.fitters.squares_proof import *
rng=np.random.default_rng(int(sys.argv[1]))
F=[(sp.Weibull,(10,2.)),(sp.LogNormal,(1,.5)),(sp.LogLogistic,(10,3.)),(sp.Normal,(20,2.)),(sp.Logistic,(20,2.)),(sp.Gumbel,(20,2.)),(sp.GumbelLEV,(20,2.)),(sp.Exponential,(.1,)),(sp.Rayleigh,(3.,))]
tot=collections.Counter(); tf=tc=0; T=time.time()
it=0
while time.time()-T<45:
    D,par=F[it%9]; it+=1; n=int(rng.choice([3,4,5,8,12,40]))
    kind=rng.integers(4)
    x=D.random(n,*par,random_state=rng)
    if kind==1: x=rng.lognormal(1,1.5,n)
    if kind==2: x=np.round(x)+1
    c=rng.choice([[0],[0,1],[0,0,1,-1]][rng.integers(3)],n)
    t0=time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); m=D.fit(x,c=c,how='MSE')
    except ValueError: continue
    t1=time.perf_counter()
    d=m.data
    if -1 in d['c']:
        o=turnbull(d['x'],d['c'],d['n'],d['t'],estimator='Fleming-Harrington'); X,p=o['x'],1-o['R']; k=np.isfinite(X); X,p=X[k],p[k]
    else:
        X,r,dd=xcnt_to_xrd(d['x'],d['c'],d['n'],d['t']); p=1-fleming_harrington(r,dd)
    S=np.sum((m.ff(X)-p)**2)
    t2=time.perf_counter()
    e=best_exists(D,X,p,S); v=least_squares_ceiling(D,X,p,m.params); t3=time.perf_counter()
    tf+=t1-t0; tc+=t3-t2
    key=(e[0],'none' if v is None else 'open' if v.short_by is None else 'better' if v.better is not None else 'proven',len(w))
    tot[key]+=1
    if key[1] in('better','open') or (key[0] is not True): print(D.name,n,np.round(X,3).tolist() if len(X)<9 else '',np.round(p,3).tolist() if len(X)<9 else '',e,'%.6g'%S,v,'%.3f'%(t3-t2),len(w),'step' if 'mass' in e[1] else '')
print(tot,'fit',tf,'check',tc)
