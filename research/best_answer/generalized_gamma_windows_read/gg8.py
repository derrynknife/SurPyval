import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
r=np.random.default_rng([152,0]); 
for name,n,tr,tl in (("15",15,14.,None),("40",40,20.,1.)):
    y=10*r.weibull(1.5,300); y=y[(y<tr)&(y>(tl or 0))][:n]; m=sp.GeneralizedGamma.fit(y,tr=tr,tl=tl)
    if name=="40":
        t=time.time(); b=m.bootstrap(25,random_state=1); print(name,"%.1f s"%(time.time()-t),b.no_maximum,b.unverified,flush=True)
