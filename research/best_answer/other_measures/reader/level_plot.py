"""A probability plot whose positions are all level (one age of failure, on_d_is_0=True): the best line has slope 0 and is no member."""
import warnings,numpy as np,surpyval as sp
for d in(sp.Normal,sp.Weibull,sp.Gumbel,sp.Uniform):
    for x,c in (([.2,.5,.7],[0,1,1]),([3.,3.,5.,9.],[0,0,1,1])):
        for rr in("y","x"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: m=d.fit(x,c=c,how="MPP",on_d_is_0=True,rr=rr); q=m.maximum_check().status if hasattr(m,"maximum_check") else "-"; print(d.name,x,rr,m.params,q,getattr(m,"maximum_exists","-"),"warns" if w else "silent")
                except Exception as e: print(d.name,x,rr,type(e).__name__,str(e)[:60])
