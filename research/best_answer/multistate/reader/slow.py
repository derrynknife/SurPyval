"""The fits that a minute was not enough for, without a limit."""
import sys,time,warnings,json
import numpy as np, surpyval as sp
from bat import visits,T
warnings.simplefilter("ignore"); np.seterr(all="ignore")
for nm,s in (("two ends",19),("two ends",31),("two ends",32),("two ends",38),("illness",24),("two way",33),("recovery",9)):
    K,tr=T[nm]; k,r,x,st,i=visits(s,K,tr); t=time.perf_counter()
    try: m=sp.ParametricPanelMultiState.fit(x,st,i=i,transitions=tr,dist=sp.Weibull); o=(m.maximum,round(float(m.neg_ll()),6))
    except Exception as x_: o=(type(x_).__name__,)
    print(nm,s,"visits",len(x),round(time.perf_counter()-t,1),"s",o,flush=True)
