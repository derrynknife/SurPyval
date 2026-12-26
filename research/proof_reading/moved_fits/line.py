import warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression.accelerated_life import AcceleratedLife,Linear
def data(part,s):
    r=np.random.default_rng([77,part,s]); n=int(r.integers(6,14)); x=np.round(5*r.weibull(1.2,n)+.05,2); Z=r.normal(size=(n,1)).round(1); c=(r.random(n)<.25).astype(int); c[0]=0
    if s%4==0: c=np.where(r.random(n)<.2,-1,c); c[0]=0
    if s%5==0: Z=np.round(Z)
    return x,np.abs(Z*2).round()+1,c
x,Z,c=data(1,103)
for d in (sp.Weibull,sp.Exponential):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=AcceleratedLife(d,Linear).fit(x,Z,c=c)
    print(m.maximum,m.neg_ll(),m.params,"warnings",len(w),{str(q.message)[:120]+" "+q.filename.split("/")[-1] for q in w})
print(sorted(zip(Z[:,0],x,c)))
