"""How often the refit to the data themselves is not the fit, to the last digit, when worked out together."""
import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters.direct_shape import solve_many
r=np.random.default_rng(9810)
for law in ("Weibull","Gumbel","GumbelLEV"):
    for n in (4,6,10,20):
        k=0
        for _ in range(200):
            x=10*r.weibull(1.5,n)+.05; c=(r.random(n)<.3).astype(int); c[0]=0
            if law!="Weibull": x=np.log(x)
            if law=="GumbelLEV": x,c=-x,-c
            try: m=getattr(sp,law).fit(x,c=c)
            except Exception: continue
            from surpyval.univariate.parametric import _bootstrap as B
            w=B._rows(m); q=solve_many(m.dist,w["x"][:,0],w["c"],w["n"][None,:])[0]; k+=not np.array_equal(q,m.params)
        print(law,n,"not the same to the last digit",k,"of 200")
