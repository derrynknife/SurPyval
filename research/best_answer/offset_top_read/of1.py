# (t - log(1+t))/t^2 as written before, now, and by 50 digits; then the whole slope of _top near a far offset and near the first failure
import numpy as np,mpmath as mp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=700
from numpy.polynomial.polynomial import polyval
S=(-1.0)**np.arange(17)/np.arange(2.0,19.0)
def new(t):
    sm=np.abs(t)<.1; so=np.where(sm,1.,t); q=(so-np.log1p(so))/so**2; return np.where(sm,polyval(np.where(sm,t,0.),S),q)
def old(t,w):
    sm=np.abs(t)<1e-3; so=np.where(sm,1.,t); q=(so-np.log(np.where(sm,1.,w)))/so**2; return np.where(sm,.5-t/3+t*t/4,q)
def keep(t,w):
    sm=np.abs(t)<.1; so=np.where(sm,1.,t); q=(so-np.log(np.where(sm,1.,w)))/so**2; return np.where(sm,polyval(np.where(sm,t,0.),S),q)
f=lambda t:(t-mp.log(1+t))/t**2
W={"old":0,"new":0}
for t in np.r_[np.linspace(-.0999999,.0999999,2001),10.**np.arange(-300,-1,7),-.1,.1,.0999999999,-.5,.5,10,1e10,1e300]:
    if t==0: continue
    x=f(mp.mpf(float(t))); W["old"]=max(W["old"],abs(float(old(np.array(t),np.array(1+t))/x-1))); W["new"]=max(W["new"],abs(float(new(np.array(t))/x-1)))
print("greatest relative error",W)
print("t = -1, inf, nan, -1.5:",new(np.array([-1.,np.inf,np.nan,-1.5])),old(np.array([-1.,np.inf,np.nan,-1.5]),np.array([0,np.inf,np.nan,-.5])))
print("near the first failure: w = (1-s) + s g with g tiny")
for s1 in(1e-3,1e-6,1e-9,1e-12,1e-15):
    for g in(1e-3,1e-9,1e-12):
        s=1-s1; d=g-1; t=np.array(s*d); w=np.array((1-s)+s*g); T=mp.mpf(s)*(mp.mpf(g)-1); x=f(T); print("1-s %g g %g"%(s1,g),"old %.1e new %.1e kept %.1e"%tuple(abs(float(v/x-1)) for v in(old(t,w),new(t),keep(t,w))))
