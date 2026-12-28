"""Levels just below, at and past the ridge, where the region has thin parts: the quick bounds beside the searches."""
import sys,warnings,time;warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.stats import chi2
from surpyval.univariate.parametric import _beta4_region as B
from surpyval.univariate.parametric.distributions.beta4 import Beta4_
i,k=int(sys.argv[1]),int(sys.argv[2]);own=Beta4_._lr_extremes;off=lambda self,mo,kd,at,cr,w:np.full((np.size(at),2),np.nan)
T=[0,0];worst=0
for s in range(i,400,k):
    r=np.random.default_rng([78,s]);n=int(r.choice([40,60,100,200]));x=2+8*r.beta(*10**r.uniform(0.08,.9,2),n)
    m=sp.Beta4.fit(x)
    if m.maximum=="no finite maximum":continue
    tops=[t for _,t in m._lr_searches()._lr_ridges().values()]
    if not tops or min(tops)<.3 or min(tops)>12: continue
    c=min(tops)*float(r.choice([.9,.98,1.01,1.05,1.3,2.]));al=chi2.sf(c,1);q=np.quantile(x,[.05,.5,.95])
    for kind,at in(("sf",q[[int(r.integers(3))]]),("qf",[.1])):
        a=B.extremes(m,kind,at,c,(True,True))
        T[1]+=1
        if not np.isfinite(a).all():continue
        T[0]+=1;Beta4_._lr_extremes=off
        try:b=m.cb(at,on="sf",method="lr",alpha_ci=al) if kind=="sf" else m.quantile_cb(at,method="lr",alpha_ci=al)
        finally: Beta4_._lr_extremes=own
        d=float(np.abs(a.ravel()-np.ravel(b)).max());worst=max(worst,d)
        if d>1e-6: print("DIFF",s,n,"crit/top %.3f"%(c/min(tops)),kind,at,a.tolist(),np.ravel(b).tolist(),flush=True)
    print("so far",s,T,worst,flush=True)
