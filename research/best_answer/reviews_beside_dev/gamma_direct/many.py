"""Many solver runs with wild data: the answer against scipy's log-likelihood around it, ties, huge spreads, counts."""
import numpy as np,mpmath as mp,time; from scipy.special import gammaincc,gammaln; from surpyval.univariate.parametric.fitters.direct_gamma import best_gamma; from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from scipy.optimize import minimize
np.seterr(all="ignore"); r=np.random.default_rng([281228,7]); none=worst=0; far=0; top=0; tt=0; L=0; big=0
def ll(k,b,x,f,n): return np.sum(n[f]*(k*np.log(b)-gammaln(k)+k*np.log(x[f])-b*x[f]-np.log(x[f])))+np.sum(n[~f]*np.log(gammaincc(k,b*x[~f])))
for i in range(4000):
    m=int(r.choice([2,3,5,15,60])); k=10**r.uniform(-3,6); x=np.maximum(r.gamma(k,1/k,m),1e-290)*10.**r.choice([-6,0,6]); f=r.uniform(size=m)<r.choice([.15,.5,.9,1.]); f[int(r.integers(m))]=True
    if i%5==0: x=np.round(x/x.max(),1)*10+.5
    if i%7==0: x[~f]*=10**r.uniform(-9,.1)
    n=np.where(f,r.integers(1,4,m),1.)*np.where((~f)&(r.uniform()<.4),10.**r.integers(0,7),1); n=n*(2.5 if i%4==0 else 1)
    a=x[f]
    ok=a.min()<a.max() or x.max()>a.max(); t=time.time(); B=best_gamma(x,f,n); tt=max(tt,time.time()-t)
    if B is None:
        none+=ok
        if ok: print("none",i,m,k,f.sum(),x[:4],n[:4])
        continue
    if not ok: print("ANSWER WITHOUT ONE",i); continue
    big=max(big,B.gap/max(1,n.sum()*2e-16)); s=np.sqrt(np.diag(B.covariance)); L=max(L,B.looks)
    if B.params[0]>1e5: continue
    v=ll(*B.params,x,f,n)
    if np.isfinite(v): 
        w=abs(v-B.log_likelihood)/max(1,abs(v),n.sum()); worst=max(worst,w)
        if i%4==0:
            z=minimize(lambda q:-ll(*(np.exp(q)),x,f,n),np.log(B.params)+r.normal(size=2)*.3,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=4000)); top=max(top,(-z.fun-v)/max(1,abs(v),n.sum())); 
            if (-z.fun-v)>1e-9*max(1,abs(v),n.sum()): np.savez(f"rest/hi{i}.npz",x=x,f=f,n=n,z=np.exp(z.x)); print("HIGHER",i,-z.fun-v,v,B)
print("none",none,"worst level",worst,"search above by",top,"longest s",tt,"looks",L,"gap in rounding",big)
