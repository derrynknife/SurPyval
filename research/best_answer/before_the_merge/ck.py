import numpy as np,surpyval as sp,warnings
from scipy.special import betaincinv
from scipy.optimize import minimize
import surpyval.tests.univariate.parametric.test_function_bound_check as F, surpyval.tests.univariate.parametric.test_beta4_no_maximum as B
from surpyval.multistate import ParametricMultiState
warnings.simplefilter('ignore')
S={'interior':B._INTERIOR,'r0':np.random.default_rng(0).beta(1.5,3,50),'r3356':np.random.default_rng([33,56]).beta(2,3,100),'far':np.round(10+betaincinv(1.26,1.26,(np.arange(400)+.5)/400),4)}
for k,x in S.items():
    m=sp.Beta4.fit(x); x=np.sort(x)
    # a own witness: a -> first failure, alpha 0.5, rest of the parameters as fitted
    ll=[float(np.sum(sp.Beta4.log_df(x,.5,m.params[1],x[0]-d,m.params[3]))) for d in (1e-10,1e-100*0+1e-14)]
    print('Beta4',k,m.maximum,m.maximum_exists,-m.neg_ll(),'exact rows only, n =',len(x))
for i,q in enumerate([F.BY_THE_POWER_LAW,[8.647,9.142,7.965,7.824,9.337,4.147,10.21,3.933,8.193,6.038,3.104,1.886,7.135]]):
    x=np.asarray(q[0] if isinstance(q,tuple) else q,float).ravel()
    try: r=sp.ExpoWeibull.fit(x).maximum
    except Exception as e: r=type(e).__name__
    n=len(x); L=np.log(x); s=n/np.sum(L.max()-L); pl=n*np.log(s)-s*np.sum(L.max()-L)-np.sum(L)
    best=-1e300
    for b0 in(.5,1,2,5,20,100):
        for mu0 in(.01,.1,1,10):
            z=minimize(lambda p:-np.sum(sp.ExpoWeibull.log_df(x,*np.exp(np.clip(p,-300,300)))) if np.all(np.abs(p)<300) else 1e300,[np.log(x.max()*.9),np.log(b0),np.log(mu0)],method='Nelder-Mead',options=dict(maxiter=4000,fatol=1e-11,xatol=1e-9)); 
            if np.isfinite(z.fun): best=max(best,-z.fun)
    print('power law sample',i,n,r,'power law %.7f, best member of my search %.7f'%(pl,best))
r=np.random.default_rng(8); x=np.round(r.weibull(2,20)*100,1); y=np.minimum(x,90)
for nm in ('GeneralizedGamma','ExpoWeibull'):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    try:
        m=ParametricMultiState.fit(np.r_[y,np.round(r.weibull(2,10)*50,1)],e=[None if q>90 else 'dead' for q in x]+['ill']*10,state=['well']*30,dist=getattr(sp,nm)); print(nm,type(m).__name__)
    except Exception as e: print(nm,type(e).__name__,str(e)[:600])
  [print('W',str(q.message)[:420]) for q in w]
