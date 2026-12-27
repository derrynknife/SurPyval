import numpy as np,time,surpyval as sp
import surpyval.univariate.regression._fit_skeleton as F
n=[0]; h=F.higher_peak
def c(*a,**k): n[0]+=1; return h(*a,**k)
F.higher_peak=c
rng=np.random.default_rng(3); z=rng.normal(size=20); x=rng.weibull(1.5,20)*np.exp(-.5*z)*5
tl=np.where(rng.random(20)<.5,x*.3,-np.inf); tr=np.where(rng.random(20)<.3,x*1.5,np.inf)
for nm,f in (("ExponentialPH",sp.ExponentialPH),("AFT LogLogistic",sp.AFT(sp.LogLogistic)),("PO LogLogistic",sp.PO(sp.LogLogistic))):
    f.fit(x,Z=z,tl=tl,tr=tr); n[0]=0; t=time.time()
    for _ in range(5): m=f.fit(x,Z=z,tl=tl,tr=tr)
    a=(time.time()-t)/5; q=n[0]/5; n[0]=0; t=time.time()
    from surpyval.utils.no_maximum import quiet_maximum_warnings as Q
    with Q():
        for _ in range(5): f.fit(x,Z=z,tl=tl,tr=tr)
    print(nm,"fit %.3f s, looks %.1f; a quiet refit %.3f s, looks %.1f"%(a,q,(time.time()-t)/5,n[0]/5),m.maximum,flush=True)
