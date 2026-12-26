import numpy as np,surpyval as sp,warnings
from surpyval.multistate import ParametricMultiState
r=np.random.default_rng(8); x=np.round(r.weibull(2,20)*100,1); y=np.minimum(x,90)
for nm in ('GeneralizedGamma','ExpoWeibull'):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    try:
        m=ParametricMultiState.fit(np.r_[y,np.round(r.weibull(2,10)*50,1)],e=[None if q>90 else 'dead' for q in x]+['ill']*10,state=['well']*30,dist=getattr(sp,nm)); print(nm,type(m).__name__)
    except Exception as e: print(nm,type(e).__name__,str(e)[:600])
  [print('W',str(q.message)[:420]) for q in w]
