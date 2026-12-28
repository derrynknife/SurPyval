"""Hard samples: few units, high levels and levels by the ridge, an end given, any scale: the quick bounds beside the searches."""
import sys,warnings,json;warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.stats import chi2
from surpyval.univariate.parametric import _beta4_region as B
from surpyval.univariate.parametric.distributions.beta4 import Beta4_
i,k,N=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);own=Beta4_._lr_extremes;off=lambda self,mo,kd,at,cr,w:np.full((np.size(at),2),np.nan)
ask=got=0
for s in range(i,N,k):
    r=np.random.default_rng([2522,s]);n=int(r.integers(5,41));sc=10.**r.integers(-6,7);p,q=10**r.uniform(.05,.9,2)
    y=r.beta(p,q,n);x=sc*(2+8*y);h=int(r.integers(4));fx=[{},{"a":2*sc},{"b":10*sc},{"a":2*sc,"b":10*sc}][h]
    try:m=sp.Beta4.fit(x,**({"fixed":fx} if fx else {}))
    except Exception as e:continue
    if m.maximum=="no finite maximum":continue
    tops=[t for _,t in m._lr_searches()._lr_ridges().values()]
    c=float(chi2.isf(float(r.choice([.2,.1,.05,.01,.001])),1))
    if tops and r.random()<.5: c=min(tops)*float(r.choice([.9,.97,1.01,1.05,1.3,2.]))
    if not .01<c<20:continue
    al=float(chi2.sf(c,1));kind=("sf","qf","param")[int(r.integers(3))]
    at=float(np.quantile(x,r.choice([.1,.3,.5,.7,.9]))) if kind=="sf" else float(r.choice([.01,.1,.5,.9])) if kind=="qf" else int(r.integers(4))
    if kind=="param" and ("alpha","beta","a","b")[at] in fx:continue
    ask+=1;a=B.extremes(m,kind,[at],c,(True,True))[0]
    if not np.isfinite(a).all():continue
    got+=1;Beta4_._lr_extremes=off
    try:b=np.ravel(m.cb([at],on="sf",method="lr",alpha_ci=al) if kind=="sf" else m.quantile_cb([at],method="lr",alpha_ci=al) if kind=="qf" else m.param_cb(("alpha","beta","a","b")[at],method="lr",alpha_ci=al))
    except Exception as e:print("today refuses",s,str(e)[:100],flush=True);continue
    finally:Beta4_._lr_extremes=own
    est=float(m.sf([at])[0] if kind=="sf" else m.qf([at])[0] if kind=="qf" else m.params[at])
    rel=[(abs(u-est)-abs(v-est))/max(abs(v-est),1e-300) for u,v in zip(a,b)]   # below 0: the quick end is shorter
    print(json.dumps([s,n,sc,h,round(c,3),round(min(tops),3) if tops else None,kind,at,["%.1e"%z for z in rel]]+([a.tolist(),b.tolist()] if max(map(abs,rel))>1e-6 else [])),flush=True)
print("asked",ask,"answered",got,flush=True)
