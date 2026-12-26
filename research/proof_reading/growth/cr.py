import warnings,numpy as np
from surpyval.recurrent import CrowAMSAADiscrete
for F,N in (([1,2],[3,2]),([4,7,0],[12,9,1]),([11,8],[11,27]),([0,1,1,2,1,2],[3,2,2,3,1,2])):
    F,N=np.array(F,float),np.array(N,float)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=CrowAMSAADiscrete.fit(F,N)
        except Exception as e: print(F,N,type(e).__name__,str(e)[:150]); continue
    l,b=m.params; T=np.r_[0,np.cumsum(N)]; f=l*np.diff(T**b)/N
    print(F,N,m.params,m.maximum,"f",f.round(4),[str(z.message)[:60] for z in w])
