import numpy as np,surpyval as sp,itertools; from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR
c=dict(L=sp.LogLogistic.from_params([1.3755219809784147,.0030690324905350004]),G=sp.Gumbel.from_params([35.587776475368756,8.896944118842189]),X=sp.ExpoWeibull.from_params([.4631677966526257,.03571176604134612,.4178066490481388]))
for k in ("LG","LX","GX","LGX"):
    p=PCR.from_fitted({q:c[q] for q in k}); t=np.array([1e-9,.7,3.,1e3,np.inf]); print(k,sum(p.cif(t,q) for q in k)/p.ff(t)-1)
print(c["G"].ff(np.array([0.,-1e3])))
