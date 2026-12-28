import numpy as np,surpyval as sp,warnings,time; warnings.simplefilter("ignore")
for s in range(1,13):
    for G,per in((8,30000),(4,30000),(2,30000),(4,15000)):
        r=np.random.default_rng([9004,s]); x=10+r.exponential(1,G*per)/.1; t=time.time()
        m=sp.ExponentialFrailty.fit(x,groups=np.repeat(np.arange(G),per),tl=10.)
        rate=G*per/(x-10).sum(); ll=G*per*(1-np.log(rate))
        print(s,G,per,m.maximum,m.theta,"%.2e"%(m._neg_ll-ll),round(time.time()-t,1),flush=True)
