import numpy as np,time,warnings,surpyval as sp; warnings.simplefilter("ignore")
r=np.random.default_rng(1)
for n in (30,1000):
    x=10*r.weibull(1.5,n); c=(r.random(n)<.3).astype(int); m=sp.Weibull.fit(x,c=c)
    for nm,f in (("cb bootstrap",lambda:m.cb([5.],method="bootstrap",n_boot=1000,random_state=1)),("bootstrap()",lambda:m.bootstrap(1000,random_state=2)),("mean bca",lambda:m.mean_cb(method="bca",n_boot=1000,random_state=3))):
        t=time.time(); f(); print(n,nm,round(time.time()-t,2),"s")
