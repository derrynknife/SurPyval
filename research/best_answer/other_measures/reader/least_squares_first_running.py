# Theorem 16.4: best_exists says True iff the ages are as the theorem states, and then a member no worse than the step is found
import numpy as np,surpyval as sp,collections,time
from scipy import stats,optimize as so
from surpyval.univariate.parametric.fitters import squares_proof as q
np.seterr(all="ignore"); rng=np.random.default_rng(16); t0=time.time(); C=collections.Counter(); bad=[]
G={"Normal":(stats.norm.cdf,2**.5),"LogNormal":(stats.norm.cdf,2**.5),"Logistic":(stats.logistic.cdf,2.),"LogLogistic":(stats.logistic.cdf,2.),"GumbelLEV":(stats.gumbel_r.cdf,np.inf),"Weibull":(stats.gumbel_l.cdf,0.),"Gumbel":(stats.gumbel_l.cdf,0.)}
for i in range(2500):
    nm=list(G)[i%7]; F,k=G[nm]; m=int(rng.integers(3,6)); j=int(rng.integers(1,m-1)); y=np.sort(rng.uniform(.5,5,m)); down=y[j]-y[j-1]
    if rng.random()<.5 and np.isfinite(k) and k>0: y[j+1:]+=y[j]+down*k*rng.choice([.98,1.02])-y[j+1]
    p=np.r_[np.zeros(j),np.sort(rng.uniform(.01,.99,m-j))]; x=np.exp(y) if nm in("LogNormal","LogLogistic","Weibull") else y
    g=q.best_exists(getattr(sp,nm),x,p)[0]; t=(y[j+1]-y[j])<k*down; C[nm,g]+=1
    if (g is True)!=t or g is False: bad.append((nm,y,p,g,t)); continue
    if t:
        S=np.sum((1-p[j+1:])**2); f=lambda v:np.sum((F(np.exp(v[1])*(y-y[j])+v[0])-p)**2)-S
        dist=stats.gumbel_r if k==np.inf else (stats.norm if k<2 else stats.logistic); c=dist.ppf(p[j])
        best=min(f((c,lb)) for lb in np.linspace(-3,8,600)-np.log(down)); best=min(best,min(so.minimize(f,(c,lb),method="Nelder-Mead").fun for lb in(0,1.,2.)))
        C["member no worse",best<=1e-15]+=1
print(dict(C),"differ",len(bad),bad[:2],round(time.time()-t0))
