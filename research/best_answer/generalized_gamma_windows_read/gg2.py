# by hand: the author's sample, the 35 lives, and each law in mpmath integrals; members on the way to it. seeds first
import mpmath as mp,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore"); mp.mp.dps=30
from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W; from surpyval.tests.univariate.parametric.test_bound_check import X_TRUNCATED as XT
x=np.array(XT); n=len(x); T=13.513035437082303; M=x.max()
from scipy.optimize import minimize_scalar
f=lambda k: -(n*np.log(k)+(k-1)*np.log(x).sum()-n*k*np.log(M)); r=minimize_scalar(f,bounds=(.01,60),method="bounded",options=dict(xatol=1e-12)); print("35 lives: power law up to the last failure",-r.fun,"power",r.x)
g=lambda k: -(n*np.log(k)+(k-1)*np.log(x).sum()-n*k*np.log(T)); print("power law up to tr",-minimize_scalar(g,bounds=(.01,60),method="bounded").fun)
m=sp.GeneralizedGamma.fit(x,tr=T); print("fit",m.params,-m.neg_ll(),m.maximum); D=sp.GeneralizedGamma
def exact(p):  # the truncated likelihood by integrals of the density on the log age
    mu,s,Q=map(mp.mpf,map(float,p)); h=lambda v: mp.exp(((v-mu)/s*Q-mp.exp(Q*(v-mu)/s))/Q**2) if Q else mp.exp(-((v-mu)/s)**2/2)
    v=[mp.log(float(q)) for q in x]; w=s*mp.fabs(Q)+s if Q else s; lt=mp.log(T); top=min(lt,mu+40*s/ max(mp.fabs(Q),1)); Z=mp.quad(h,[mp.log(M)-60*s*(1+mp.fabs(Q)),mp.log(M)-8,mp.log(M)-2,mp.log(M),lt])
    return float(sum(mp.log(h(q)) for q in v)-n*mp.log(Z)-sum(v))
print("fit by integrals",exact(m.params))
for Q in(20,1e2,1e3,1e4): 
    p=(np.log(M)+ 0/Q,1/(Q*r.x),Q); print("a member towards the law, Q",Q,-float(D._neg_ll_func(m.surv_data,*p,0.,0.,1.)))
