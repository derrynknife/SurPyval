import sys,json; sys.path.insert(0,'.'); import numpy as np, warnings, surpyval as sp
def dat(s):
    r=np.random.default_rng(5000+s); n=int(r.integers(6,16)); x=np.round(r.weibull(1.5,n)*10+1,1); c=(r.random(n)<.2).astype(int); z=np.round(r.normal(size=n),1)
    if s%3==0: z[np.argmin(x)]=-6.; c[np.argmin(x)]=0
    return x,c,z+r.choice([20.,60.,300.])
out={}
for s in range(int(sys.argv[2]),int(sys.argv[3])):
    x,c,z=dat(s)
    for q in ("LogLogistic","Logistic"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=sp.PH(getattr(sp,q)).fit(x,Z=z[:,None],c=c); p=[float(v) for v in m.params]
                ends=np.asarray(getattr(sp,q).qf(np.array([.01,.99]),*p[:2]),float)
                sd=np.log(x) if q=="LogLogistic" else x; e=np.log(ends) if q=="LogLogistic" else ends
                out[f"{s} {q}"]=dict(ll=-float(m.neg_ll()),max=m.maximum,p=p,width=float((e[1]-e[0])/np.ptp(sd)),said=[str(v.message)[:200] for v in w],z=float(z.mean()))
            except Exception as err: out[f"{s} {q}"]=dict(err=str(err)[:100])
json.dump(out,open(sys.argv[1],"w"))
