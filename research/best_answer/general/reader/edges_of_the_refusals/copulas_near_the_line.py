import numpy as np, warnings, surpyval as sp
from surpyval.multivariate import Clayton, Frank
warnings.simplefilter("ignore")
rng=np.random.default_rng(20261226); x=np.sort(rng.weibull(1.5,8)*10)
for d in (0,3e-11,3e-10,3e-9,3e-7,1e-4):
    y=x.copy(); y[3]*=1+d
    for C in (Clayton,Frank):
        for how in ("MLE","IFM"):
            try: m=C.fit(np.c_[x,y],margins=[sp.Weibull,sp.Weibull],how=how); print(d,C.name,how,m.maximum,m.maximum_exists,m.params)
            except Exception as e: print(d,C.name,how,type(e).__name__,str(e)[:140])
