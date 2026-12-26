import surpyval as sp,numpy as np,warnings,time
from surpyval.recurrent import *
import surpyval.recurrent as R
def t(n,f):
    a=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); r=str(getattr(m,'maximum','-'))
        except Exception as e: r=type(e).__name__+' '+str(e)[:500]
    print('##',n,'|',r,'| %.0f s'%(time.time()-a)); [print('   W',str(q.message)[:700]) for q in w]
r=np.random.default_rng(4); x=np.cumsum(np.round(10*r.beta(2,2,14),2)+.01)
for nm in('GeneralizedRenewal','ARA','GeneralizedOneRenewal'):
    if hasattr(R,nm):
        for l in('ExpoWeibull','GeneralizedGamma','Weibull'): t(nm+' '+l,lambda:getattr(R,nm).fit(x,dist=getattr(sp,l)))
from surpyval import multistate as M
print([a for a in dir(M) if a[0].isupper()][:20])
