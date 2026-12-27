import surpyval as sp,numpy as np,time,warnings,json; warnings.simplefilter("ignore")
x=10*np.random.default_rng(1).weibull(1.5,30)+.1
for h in ("MPS","MOM"):
    for l in ("Weibull","LogNormal","LogLogistic"):
        t=[]
        for _ in range(12): a=time.time(); m=getattr(sp,l).fit(x,how=h); t.append(time.time()-a)
        q=sp.from_dict(json.loads(json.dumps(m.to_dict()))); print(h,l,"ms",round(1e3*min(t),1),m.maximum,getattr(m,"maximum_gap",None),"restored",q.maximum)
