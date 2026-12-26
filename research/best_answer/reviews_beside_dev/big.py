"""Time on larger data and the bounds, both trees."""
import sys,numpy as np
from common import run; from surpyval import *; from surpyval.univariate.regression.frailty import Frailty
from surpyval.univariate.competing_risks import CompetingRisksFrailty
cases=[]
for G,m in ((10,10),(40,10),(200,5),(50,60),(1000,2)):
  for th in (0,.5):
    r=np.random.default_rng([55,G,int(th*10)]); g=np.repeat(np.arange(G),m); N=G*m; u=r.gamma(1/th,th,G) if th else np.ones(G)
    Z=np.column_stack([r.normal(size=N),r.integers(0,2,N)]); x=10*(r.exponential(size=N)/(np.maximum(u[g],1e-4)*np.exp(Z@[.5,-.3])))**(1/1.5); e=r.uniform(5,25,N); c=(x>e).astype(int); x=np.minimum(x,e); k=dict(Z=Z,c=c,groups=g)
    for f in ("gamma","lognormal","inverse_gaussian","positive_stable"): cases.append((f"G{G} param {f} m{m} th{th}",lambda f=f,x=x,k=k: Frailty(Weibull,family=f).fit(x,**k)))
    for f in ("gamma","lognormal","inverse_gaussian","positive_stable"):
        if f in("gamma","lognormal") or N<=1000: cases.append((f"G{G} cox {f} m{m} th{th}",lambda f=f,x=x,k=k: CoxFrailty.fit(x,family=f,tie_method="breslow",**k)))
    ev=[None if q else "ab"[int(j)] for q,j in zip(c,r.integers(0,2,N))]
    cases.append((f"G{G} cr W m{m} th{th}",lambda x=x,Z=Z,ev=ev,g=g:CompetingRisksFrailty.fit(x,Z,ev,groups=g)))
    cases.append((f"G{G} me x m{m} th{th}",lambda x=x,k=k:CoxMixedEffects.fit(x,**k)))
run(cases,sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
