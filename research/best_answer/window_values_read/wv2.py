import time,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
x=[130000.0,169000.0,155000.0,134000.0,155000.0]
for D in(sp.Normal,sp.LogNormal,sp.Weibull,sp.Logistic):
    m=D.fit(x,tr=174850.0); t=time.time(); b=m.cb([155000.],method="lr"); print(D.name,m.maximum,repr(b.tolist()),"%.1fs"%(time.time()-t),flush=True)
