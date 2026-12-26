"""A maximum without limits need not be one between limits: late entry, two
groups, each with a hazard that rises beside 1/age, the first young and failing
fast, the second old and failing slowly."""
import warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
def fit(D,lim,x,Z,c,tl):
    f=sp.ProportionalHazardsFitter("limited",D,LogLinearPhi.phi,"mine",phi_bounds=lambda Z:((-lim,lim) if lim else (None,None),)*Z.shape[1],phi_param_map=lambda Z:{f"beta_{i}":i for i in range(Z.shape[1])},phi_init=lambda Z:np.zeros(Z.shape[1]))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(x,Z=Z,c=c,tl=tl); return m.maximum,m.maximum_exists,round(float(m.neg_ll()),6),m.params,[str(v.message)[:120] for v in w],m.maximum_check().__class__.__name__
        except Exception as e: return type(e).__name__,str(e)[:140]
a=np.r_[1.6,1.7,1.8,1.9,1.95,1.85,2.0]; b=np.r_[np.full(12,200.),180.,190.]
x=np.r_[a,b]; Z=np.r_[np.zeros(7),np.ones(14)][:,None]; c=np.r_[0,0,0,0,0,0,1,np.ones(12,int),0,0]; tl=np.r_[np.ones(7),np.full(14,100.)]
for D in (sp.Weibull,sp.LogNormal,sp.Gompertz,sp.LogLogistic,sp.Gamma):
    print(D.name,"free   ",fit(D,None,x,Z,c,tl)); 
    for l in (.5,.01): print(D.name,"limit",l,fit(D,l,x,Z,c,tl))
print("one age", *[fit(sp.Weibull,l,np.full(6,3.),np.arange(6)[:,None]%2,np.zeros(6,int),None) for l in (None,5.)],sep="\n  ")
print("one age, some run", *[fit(sp.Weibull,l,np.array([3.,3,3,3,5,2]),np.arange(6)[:,None]%2,np.array([0,0,0,0,1,1]),None) for l in (None,5.)],sep="\n  ")
