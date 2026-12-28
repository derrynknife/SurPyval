import time,warnings,numpy as np,surpyval as sp,resource; x=np.array([2,3,4,5,5.5,6,7,9,12,20,8,15.]); c=np.r_[np.zeros(10,int),1,1]
def go(l,D,**k):
    t=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=D.fit(**k,solve=True); v=(m.maximum,m.maximum_gap,m.params.round(6).tolist(),float(-m.neg_ll()))
        except Exception as e: v=type(e).__name__+str(e)[:90]
    print(l,D.name,round(time.time()-t,1),"s",v,[str(q.message)[-150:] for q in W],"MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
F=(sp.ExpoWeibull,sp.GeneralizedGamma)
for D in F:
    go("tl=0",D,x=x,c=c,tl=0); go("tl zeros",D,x=x,c=c,tl=np.zeros(12)); go("tl=1",D,x=x,c=c,tl=1.); go("counts 1e6",D,x=x,c=c,n=np.full(12,10**6)); go("ties 1e5",D,x=np.tile(x,8000),c=np.tile(c,8000))
r=np.random.default_rng(3)
for N in(20000,100000,150000):
    y=r.weibull(1.5,N)*10; k=(r.uniform(size=N)<.3)*1
    for D in F: go(f"N={N}",D,x=y,c=k)
N=20000; y=r.weibull(1.5,N)*10; q=r.uniform(size=N)<.2
for D in F: go("a fifth in intervals 20000",D,xl=np.where(q,y*.9,y),xr=np.where(q,y*1.1,y))
