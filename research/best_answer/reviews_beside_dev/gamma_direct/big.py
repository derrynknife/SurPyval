import numpy as np,surpyval as sp,warnings,time,resource,sys; warnings.simplefilter("ignore"); print(sp.__file__[:22])
for N,k,p in((10**4,2.5,.5),(10**5,2.5,.5),(10**6,2.5,.5),(10**6,2.5,0),(10**6,.05,.9),(10**6,300.,.999)):
    r=np.random.default_rng([281228,6]); x=r.gamma(k,1/k,N); e=r.gamma(k,1/k,N) if p==.5 else np.full(N,np.quantile(x,1-p)*1.) if p else np.full(N,np.inf); e=e*(r.uniform(.9,1.,N) if p>.5 else 1); c=(x>e)*1; y=np.maximum(np.minimum(x,e),1e-250)
    t=time.time(); m=sp.Gamma.fit(y,c=c); print(N,k,p,"failed",int((c==0).sum()),round(time.time()-t,2),"s",m.maximum,m.optimizer,m.params,m.maximum_gap,"ll",repr(float(m.log_likelihood)),"MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
