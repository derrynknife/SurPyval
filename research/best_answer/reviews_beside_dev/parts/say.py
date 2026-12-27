"""What each fit says of its best answer, and what is left of it after saving."""
import numpy as np,surpyval as sp,warnings,json; warnings.simplefilter("ignore")
r=np.random.default_rng(1); Z=r.normal(size=(20,2)); x=np.exp(Z@[.4,-.3]+r.normal(size=20)*.5)*9; g=[0]*20
for F in (sp.WeibullAFT,sp.WeibullPH,sp.LogNormalAFT,sp.AFT(sp.LogLogistic)):
    for how in ("MLE","MOM","MPS"):
        m=F.fit(x,Z,how=how); a=m.maximum_check(); q=sp.from_dict(json.loads(m.to_json())) if hasattr(m,"to_json") else sp.from_dict(m.to_dict())
        print(F.fit.__self__,how,"|",m.maximum,m.maximum_exists,a.status,a.measure,a.theorem,"|",a.why[:110],"| saved",q.maximum,q.maximum_exists,getattr(q,"how",None))
for D in (sp.Weibull,sp.Gumbel,sp.LogNormal,sp.Logistic,sp.Exponential,sp.Gamma,sp.Uniform,sp.GumbelLEV):
    for how in ("MLE","MPS","MOM","MSE","MPP"):
        try: m=D.fit(x,how=how)
        except Exception as e: print(D.name,how,type(e).__name__); continue
        a=m.maximum_check(); q=sp.from_dict(json.loads(m.to_json())); b=q.maximum_check(); s=lambda t,z:(t.maximum,t.maximum_gap,t.maximum_exists,z.status,z.gap,z.measure,z.theorem,z.exists_theorem)
        print(D.name,how,m.optimizer,s(m,a),"SAVED SAME" if s(m,a)==s(q,b) else ("saved",s(q,b)))
m=sp.Weibull.fit(x,how="MPS"); m2=m.rescale_time(2.) if hasattr(m,"rescale_time") else None
if m2 is not None: print("rescaled",m2.maximum,m2.maximum_gap,m2.maximum_exists,m2.maximum_check().status)
import copy; m3=copy.deepcopy(m); m3.params=np.array(m3.params)*1.1; print("changed",m3.maximum,m3.maximum_exists,m3.maximum_check().status)
print(str(m.maximum_check())); print(str(sp.Weibull.fit(x,how="MOM").maximum_check()))
