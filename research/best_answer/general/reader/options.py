import surpyval as sp,numpy as np,warnings
from surpyval.utils.maximum_check import options_of,existence
from surpyval.univariate.regression._covariate_link import CovariateLink
warnings.simplefilter("ignore"); rng=np.random.default_rng(3); n=60; Z=rng.normal(size=(n,2)); x=np.round(10*rng.weibull(1.5,n)*np.exp(-.4*Z[:,0]),2)+.1; c=(rng.random(n)<.2).astype(int); e=np.where(c==1,None,rng.choice(["a","b"],n)).astype(object)
def go(name,f):
    try: m=f(); print(f"{name:52s}",type(m).__name__,options_of(m),"penalty" if getattr(m,"penalty",None) is not None else "")
    except Exception as ex: print(f"{name:52s} {type(ex).__name__} {str(ex)[:110]}")
for nm in ("CoxPH","WeibullPH","WeibullAFT","WeibullPO","ProportionalOdds","AdditiveHazards","AalenAdditive","WeibullAH"):
    d=getattr(sp,nm,None)
    if d is None: print(nm,"-"); continue
    go(nm,lambda: d.fit(x,Z,c=c)); go(nm+" penalizer=0.1",lambda: d.fit(x,Z,c=c,penalizer=.1)); go(nm+" penalizer=0",lambda: d.fit(x,Z,c=c,penalizer=0.0))
    if nm.startswith("Weibull"): go(nm+" fixed",lambda: d.fit(x,Z,c=c,fixed={"beta":1.5}))
from surpyval.univariate.regression import *
go("FineGray pen",lambda: sp.FineGray.fit(x,Z,e,event="a",penalizer=.1))
go("CompetingRisksPH pen",lambda: sp.CompetingRisksProportionalHazards.fit(x,Z,e,penalizer=.1))
go("RoystonParmarRegression",lambda: sp.RoystonParmarRegression().fit(x,Z,c=c)); go("RoystonParmarRegression pen",lambda: sp.RoystonParmarRegression().fit(x,Z,c=c,penalizer=.1))
go("frailty pen",lambda: sp.WeibullFrailty.fit(x,Z,np.repeat(range(12),5),c=c,penalizer=.1)); go("frailty",lambda: sp.WeibullFrailty.fit(x,Z,np.repeat(range(12),5),c=c))
go("service ageing",lambda: sp.ServiceAgeing)
m=sp.Weibull.fit(x,fixed={"beta":1.5}); r=sp.Weibull.fit(x)
print("fixed Weibull",options_of(m),m.maximum_check().status,repr(m.maximum_check().theorem),repr(m.maximum_check().exists_theorem))
import inspect,copy,pickle
print(inspect.signature(m.to_dict))
for data in (False,True):
    try: k=type(m).from_dict(m.to_dict(**({"with_data":True} if data else {})))
    except Exception as ex: print(ex); continue
    print("read back",data,options_of(k),k.maximum_check().status,repr(k.maximum_check().theorem),repr(k.maximum_check().exists_theorem))
k=pickle.loads(pickle.dumps(m)); print("pickled",options_of(k),repr(k.maximum_check().theorem))
# one-sample oddities: weights that are no counts, hazard ratio, zeros, discretised, windows
for t,kw in {"weights":dict(w=rng.random(n)),"tl":dict(tl=.05),"tl 0":dict(tl=0.),"zi":dict(zi=True),"lfp+tl":dict(lfp=True,tl=.05),"lfp+w":dict(lfp=True,w=rng.random(n)),"lfp fixed":dict(lfp=True,fixed={"beta":1.5})}.items():
    try: q=sp.Weibull.fit(x,c=c,**kw).maximum_check(); print(t,q.status,"|",q.theorem,"|",q.exists_theorem)
    except Exception as ex: print(t,type(ex).__name__,str(ex)[:80])
for t,d,kw in (("LogNormal lfp+tl",sp.LogNormal,dict(lfp=True,tl=.05)),("LogNormal lfp+w",sp.LogNormal,dict(lfp=True,w=rng.random(n))),("Exponential lfp offset",sp.Exponential,dict(lfp=True,offset=True)),("Normal lfp late entry",sp.Normal,dict(lfp=True,tl=-3.)),("Exponential lfp+tl",sp.Exponential,dict(lfp=True,tl=.05)),("Weibull lfp ranges tl",sp.Weibull,dict(lfp=True,tl=.05))):
    try: q=d.fit(x,c=c,**kw).maximum_check(); print(t,q.status,"|",q.theorem,"|",q.exists_theorem)
    except Exception as ex: print(t,type(ex).__name__,str(ex)[:80])
