import warnings,time,cProfile,pstats,io,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
x=[2.,3,5,7,4,8.5]
for nm in("Gumbel","GumbelLEV","Normal","Weibull"):
    for tl in(0.,-np.inf):
        if nm=="Weibull" and tl<0: continue
        for E in(1e3,1e4,1e5,1e6,1e18,np.inf):
            m=getattr(sp,nm).fit(x,t=np.c_[np.full(6,tl),np.full(6,E)]); t=time.time(); c=m.maximum_check(); print(nm,"tl %g E %g"%(tl,E),m.maximum,c.status,"%.1fs"%(time.time()-t),flush=True)
