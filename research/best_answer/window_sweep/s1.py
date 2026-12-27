from sweep import *
import surpyval as sp,sys
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin as O
def par(f,**kw):
    def g(d):
        m=f.fit(**d,**kw); ex=[m.gamma*bool(m.offset),m.f0,m.lfp_p if m.lfp else 1.]
        s=m.surv_data if m.surv_data is not None else None
        ll=(lambda p:-f._neg_ll_func(m.surv_data,*p[:-3],p[-3],p[-2],p[-1],hr=kw.get("hr",1.)))
        return m,np.r_[m.params,ex],ll if kw.get("how","MLE") in("MLE",) else None,np.r_[m.params,ex]
    return g
seen=set()
for k in sorted(dir(sp)):
    f=getattr(sp,k)
    if not isinstance(f,O) or id(f) in seen: continue
    seen.add(id(f))
    if k in("Hypoexponential",) and "all" not in sys.argv: pass
    disc=bool(getattr(f,"discrete",False)); unit=.03 if k=="Beta" else 1.
    for kind in("L","R"):
        A,B,Z=rows(kind,disc=disc,unit=unit)
        both(k,kind,par(f),A,B,tol=2e-3)
opts=[("offset",dict(offset=True)),("lfp",dict(lfp=True)),("hr=0.5",dict(hr=.5)),("fixed",None),("MPS",dict(how="MPS")),("MPP",dict(how="MPP")),("MPP Turnbull",dict(how="MPP",heuristic="Turnbull")),("MOM",dict(how="MOM")),("MSE",dict(how="MSE"))]
for k in("Weibull","LogNormal","Gumbel","Exponential","Gamma","Rayleigh"):
    f=getattr(sp,k)
    for tag,kw in opts:
        kw=kw if kw is not None else dict(fixed={f.parameter_names[-1]:1.7 if k!="Exponential" else .1})
        for kind in("L","R"):
            A,B,Z=rows(kind); both(f"{k} {tag}",kind,par(f,**kw),A,B,tol=2e-3)
# zeros
for k in("Weibull","LogNormal","Exponential"):
    f=getattr(sp,k)
    for tag,kw in(("zi",dict(zi=True)),("zi+lfp",dict(zi=True,lfp=True))):
        for kind in("L","R"):
            A,B,Z=rows(kind); z=np.zeros(3)
            A2={**A,"x":np.r_[z,A["x"]],"c":np.r_[0,0,0,A["c"]]}; B2={**B,"x":np.vstack([np.zeros((3,2)),B["x"]]),"c":np.r_[0,0,0,B["c"]]}
            for d in(A2,B2):
                for q,v in(("tl",-inf),("tr",inf)):
                    if q in d: d[q]=np.r_[z*0+v,d[q]]
            both(f"{k} {tag}",kind,par(f,**kw),A2,B2,tol=2e-3)
