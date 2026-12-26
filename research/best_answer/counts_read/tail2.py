import surpyval as sp, numpy as np, mpmath as mp, warnings, sys
from scipy.optimize import minimize
warnings.simplefilter('ignore'); mp.mp.dps=40
def F(name,P,x):
    x=mp.mpf(x)
    if x==0: return mp.mpf(0)
    if name=='Weibull': return -mp.expm1(-(x/P[0])**P[1])
    if name=='LogNormal': return mp.ncdf((mp.log(x)-P[0])/P[1])
    if name=='LogLogistic': return 1/(1+(x/P[0])**(-P[1]))
    if name=='Exponential': return -mp.expm1(-P[0]*x)
    if name=='Rayleigh': return -mp.expm1(-x*x/(2*mp.mpf(P[0])**2))
    if name=='BirnbaumSaunders': return mp.ncdf((mp.sqrt(x/P[1])-mp.sqrt(P[1]/x))/P[0])
def true(nm,P,x): 
    P=[mp.mpf(float(v)) for v in P]; return mp.fsum(mp.log(F(nm,P,int(k))-F(nm,P,int(k)-1)) for k in x)
nm=sys.argv[1]; rng=np.random.default_rng(777)
for top in (300,3000,10**5,3*10**6,10**8):
  for low in ([2],[2,3,3],[40]):
    base=np.ceil(top*rng.weibull(1.3,12)).astype(int)+1; x=np.array(low+list(base))
    D=sp.Discretize(getattr(sp,nm)).fit(x); I=getattr(sp,nm).fit(np.column_stack([x-1,x]).astype(float),c=np.full(len(x),2))
    tD,tI=true(nm,D.params,x),true(nm,I.params,x)
    # polish the true likelihood from the better point
    b=max((tD,D.params),(tI,I.params),key=lambda q:q[0])
    r=minimize(lambda u:-float(true(nm,np.array(b[1])*(1+1e-3*u),x)-b[0]),np.zeros(len(b[1])),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-13,maxiter=160))
    top_=b[0]-r.fun
    print(nm,top,low,'D',D.maximum,'gap',D.maximum_gap and '%.0e'%D.maximum_gap,'ll err %.1e'%float(-mp.mpf(D.neg_ll())-tD),'truly short by %.2e'%float(top_-tD),'| I',I.maximum,'err %.1e'%float(-mp.mpf(I.neg_ll())-tI),'short %.1e'%float(top_-tI), '<<<' if D.maximum=='verified' and float(top_-tD)>1e-6 else '')
