import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); r=np.random.default_rng(3)
for N in(20000,50000,100000):
    y=r.weibull(1.5,N)*10; k=(r.uniform(size=N)<.3)*1
    for D in(sp.ExpoWeibull,sp.GeneralizedGamma):
        o=[]
        for q in(dict(solve=True),{}): t=time.time(); m=D.fit(y,c=k,**q); o.append((round(time.time()-t,1),m.maximum,round(float(-m.neg_ll()),6)))
        print(N,D.name,o,flush=True)
