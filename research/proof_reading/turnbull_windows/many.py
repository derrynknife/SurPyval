import numpy as np, surpyval as sp, warnings, time; warnings.simplefilter("ignore")
def own(units, d=None, seed=20261228):
    rng=np.random.default_rng(seed); x=rng.weibull(1.5,20*units)*10
    if d is None: tl=rng.uniform(0,6,20*units); tr=tl+rng.uniform(3,15,20*units)
    else:
        a=np.linspace(0,5,d); k=rng.integers(0,d,20*units); tl=a[k]; tr=tl+12.0
    ok=np.flatnonzero((x>tl)&(x<=tr))[:units]; x,tl,tr=x[ok],tl[ok],tr[ok]
    iv=rng.random(units)<.5; g=.5
    xl=np.where(iv,np.maximum(np.floor(x/g)*g,tl),x); xr=np.where(iv,np.minimum(np.ceil(x/g)*g,tr),x)
    return dict(xl=xl,xr=xr,c=np.where(xr>xl,2,0),tl=tl,tr=tr)
for what,d in (("own window 100",own(100)),("own window 200",own(200)),("own window 400",own(400)),("two windows 1000",own(1000,2)),("two windows 2000",own(2000,2)),("own window 1000",own(1000))):
    t=time.process_time(); m=sp.Turnbull.fit(**d,turnbull_estimator="Kaplan-Meier"); f=time.process_time()-t
    t=time.process_time(); c=m.maximum_check(); print(what,"| fit",round(f,2),"s |",c.status,"after",round(time.process_time()-t,1),"s |",c.why[-170:],flush=True)
