import surpyval as sp,numpy as np,time,warnings; warnings.simplefilter("ignore")
x=10*np.random.default_rng(1).weibull(1.5,30)+.1
for l in ("Exponential","Normal","Weibull"): m=getattr(sp,l).fit(x); r=getattr(m,"res","none"); print(l,m.optimizer,sorted(r.keys()) if hasattr(r,"keys") else r)
for n in (30,10000):
    y=10*np.random.default_rng(1).weibull(1.5,n)+.1; t=[]
    for _ in range(15): a=time.time(); sp.Weibull.fit(y); t.append(time.time()-a)
    print(n,"ms",round(1e3*min(t),1))
