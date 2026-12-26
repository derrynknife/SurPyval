"""The data of zero.py: the ceiling proved by hand against the likelihood, and its best value by many starts."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
x=np.array([0,1,2,3,5,5,4,8.]); e=np.array([1,1,1,1,1,1,0,0],bool)
Z=np.array([[1,1],[0,1],[0,1],[0,1],[0,1],[0,2],[0,1],[1,0.]])
def H(t,m,s): return -norm.logsf((t-m)/s)
def h(t,m,s): z=(t-m)/s; return np.exp(norm.logpdf(z)-norm.logsf(z))/s
def ll(p):
    m,s=p[0],np.exp(p[1]); r=Z@p[2:]; hz=h(x,m,s)+r; cu=H(x,m,s)+x*r
    if np.any(hz<=0) or np.any(cu<0): return -np.inf
    return np.sum(np.log(hz[e]))-cu.sum()
def ceiling(p):   # sum of the logs less 2.7 h0(5) + 0.1 K + 2.8 b
    m,s,a,b=p[0],np.exp(p[1]),p[2],p[3]; h5=h(5.,m,s); K=H(8.,m,s)+8*a; bp=max(b,0)
    return 4*np.log(h5+bp)+np.log(h5+2*bp)+np.log(h(0.,m,s)+K/8+bp)-2.7*h5-.1*K-2.8*bp
rng=np.random.default_rng(11); best=-np.inf; worst=np.inf; n=0
for _ in range(200000):
    p=np.r_[rng.uniform(0,40),rng.uniform(-4,3),rng.normal(0,rng.choice([.1,1,10])),abs(rng.normal(0,rng.choice([.1,1,10])))]
    v=ll(p)
    if np.isfinite(v): n+=1; worst=min(worst,ceiling(p)-v); best=max(best,v)
print("allowed points",n,"least (ceiling - LL)",worst)
for k in range(60):
    p=np.r_[rng.uniform(3,40),rng.uniform(-3,2),-.001,.3]
    if not np.isfinite(ll(p)): continue
    r=minimize(lambda q:-ll(q) if np.isfinite(ll(q)) else 1e9,p,method="Nelder-Mead",options=dict(maxiter=6000,xatol=1e-9,fatol=1e-10)); best=max(best,-r.fun)
print("best LL found",best)
for s in (1,.3,.1,.03,.01):   # the path that the answer names: gather at 5, a at its edge, b the least allowed
    m=5.; a=-H(8.,m,s)/8; b=max(1e-6,-a-h(0.,m,s)+1e-3); print("s",s,"LL",ll(np.r_[m,np.log(s),a+1e-12,b]))
