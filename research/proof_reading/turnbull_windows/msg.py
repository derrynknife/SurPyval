import numpy as np, pickle, surpyval as sp, warnings, time; warnings.simplefilter("ignore")
rng=np.random.default_rng(20261227)   # each unit its own window
x=rng.weibull(1.5,400)*10; tl=rng.uniform(0,6,400); tr=tl+rng.uniform(3,15,400); ok=np.flatnonzero((x>tl)&(x<=tr))[:40]
x,tl,tr=x[ok],tl[ok],tr[ok]
m=sp.Turnbull.fit(xl=np.maximum(np.floor(x),tl),xr=np.minimum(np.ceil(x),tr),c=[2]*40,tl=tl,tr=tr,turnbull_estimator="Kaplan-Meier")
t=time.time(); c=m.maximum_check(); print(m.maximum,c,time.time()-t)
from surpyval.univariate.nonparametric import _window_ceiling as W
W.window_ceiling.__defaults__=(3,)
m=sp.Turnbull.fit(xl=[0,1,0,3],xr=[1,3,1,4],c=[2]*4,n=[1,1,30,4],tl=[0,0,0,2],tr=[4,4,2,4],turnbull_estimator="Kaplan-Meier")
print("few boxes:",m.maximum_check())
