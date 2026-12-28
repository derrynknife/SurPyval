import time,warnings,resource,numpy as np,surpyval as sp
for N in(200,1000,10000,20000,100000):
    r=np.random.default_rng([281228,60,N]); x=10*r.weibull(1.7,3*N); tl=np.where(r.uniform(size=3*N)<.4,10*r.uniform(0,.8,3*N),0); tr=np.where(r.uniform(size=3*N)<.4,tl+10*r.uniform(.5,3,3*N),np.inf); k=np.flatnonzero((x>tl)&(x<tr))[:N]; x,tl,tr=x[k],tl[k],tr[k]; c=np.where(r.uniform(size=N)<.3,1,0); x=np.where(c==1,tl+(x-tl)*.7,x); c=np.where(r.uniform(size=N)<.15,-1,c); t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=sp.Weibull.fit(x,c=c,tl=tl,tr=tr,solve=True)
    t=time.time()-t; a=time.time(); s=sp.Weibull.fit(x,c=c,tl=tl,tr=tr); print(N,round(t,1),"s",m.maximum,m.maximum_gap,m.params,-m.neg_ll(),"| default",round(time.time()-a,1),s.maximum,-s.neg_ll(),[str(q.message)[:300] for q in w],"MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
