"""Each increment's log-likelihood in the Bayesian target beside 60 to 600
digits: shapes 1e-3 to 1e60 and rates about dy/dt. Seed 11 fixed first."""
import sys; sys.path.append(sys.argv[1])
import numpy as np, mpmath as mp, surpyval as sp, warnings
from surpyval.degradation import GammaProcess
from surpyval.degradation.bayes import ProcessTarget
from surpyval.utils.no_maximum import quiet_maximum_warnings
warnings.simplefilter("ignore")
r=np.random.default_rng(11)
dt=np.r_[r.uniform(.1,20,14)]; dy=r.gamma(dt*.7,1/1.3); dy[[2,5,9]]=0
x=np.r_[0,np.cumsum(dt)]; y=np.r_[0,np.cumsum(dy)]
with quiet_maximum_warnings(): T=ProcessTarget.from_readings(GammaProcess,x,y,np.zeros(15),100.,y0=0.)
def truth(k,b,z,Y,res):
    k=mp.mpf(k); 
    if not z: return k*mp.log(b)+(k-1)*mp.log(Y)-b*Y-mp.loggamma(k)
    # lower regularised: the series, or the normal limit for huge k
    s=b*res
    if k<1e5: return mp.log(mp.gammainc(k,0,s,regularized=True))
    if s<k*(1-mp.mpf(10)**-2):   # series, geometric beyond 4000 terms bounded by ratio
        t=tot=1/k; j=1
        while t>tot*mp.mpf(10)**-25: t*=s/(k+j); tot+=t; j+=1
        return k*mp.log(s)-s-mp.loggamma(k)+mp.log(tot)
    return mp.log(mp.ncdf((s-k)/mp.sqrt(k)))
worst={}
for e in [-3,-2,-1,0,1,2,3,4,6,8,12,20,40,60]:
    mp.mp.dps=60+2*max(e,0)
    for rate in (.2,.54,.7,1.5):
        a=10.**e; b=a/rate; L=T._increment_log_lik(np.array([[a,b]]))[0]
        for j in range(14):
            k=mp.mpf(a)*mp.mpf(T.dt[j]); t=truth(k,mp.mpf(b),T.zero[j],mp.mpf(T.dy[j]),mp.mpf(T.resolution))
            err=abs(float((mp.mpf(L[j])-t)/(1+abs(t)))) if np.isfinite(L[j]) else (0. if abs(t)>1e300 else np.inf)
            key=(e,bool(T.zero[j])); worst[key]=max(worst.get(key,(0,)),(err,rate,float(k),float(t),float(L[j])))
for k,v in sorted(worst.items()): print(k,"%.1e rate %s k %.3g true %.10g got %.10g"%v)
