import numpy as np,time,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import direct_windows as D
old=D._lower_end
def new(units,at,value):
    k,h=.1*at[0],.1*at[1]; f=D._best_h(units,k,h)
    if f is None: return None
    look,h=f
    if look.slope[0]>=0:
        low=D._best_h(units,1e-12*k,h)
        if low is None or low[0].slope[0]>=0: return None
        return old(units,at,value)
    return at if value<=look.value else np.array([k,h])
rng=np.random.default_rng(5); from collections import Counter; c=Counter(); w=[0,0]
for i in range(3000):
    m=int(rng.choice([3,5,10,30])); y=rng.beta(*rng.choice([.7,1,1.3],2),m); a=y.copy() if i%2 else y+rng.exponential(.05,m); b=1-y if i%2 else 1-y+rng.exponential(.05,m)
    if i%5==0: a[rng.random(m)<.5]=np.inf
    r=[]
    for j,f in enumerate((old,new)):
        D._lower_end=f; t=time.perf_counter(); s=D.best_in_windows(y,np.ones(m),a,b); w[j]+=time.perf_counter()-t; r.append(s)
    c[(r[0] is not None,r[1] is not None)]+=1
print(c,w)
r=np.random.default_rng(1)
for m in(1000,10000,100000):
    x=r.beta(.8,.8,m); a=x+1e-3*r.random(m); b=1-x+1e-3*r.random(m)
    for f in(old,new):
        D._lower_end=f; t=time.perf_counter(); s=D.best_in_windows(x,np.ones(m),a,b); print(m,s is None,round(time.perf_counter()-t,2),end=" ")
    print()
x=r.beta(.8,.8,100000)
