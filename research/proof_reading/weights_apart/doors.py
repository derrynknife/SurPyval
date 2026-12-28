"""Every model that takes w: record each call to the direct one-sample solution
and to the closed forms, and with what weights."""
import warnings, numpy as np, surpyval as sp, inspect
warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import direct_shape as ds, mle, direct_normal
print(sp.__file__)
log=[]
inner=ds._solved
import sys
def spy(dist,x,c,n,t):
    out=inner(dist,x,c,n,t); f=sys._getframe(1); d=f.f_locals.get("data"); w=getattr(d,"w",None)
    if out is not None and w is not None: log.append(float(np.ptp(w)))
    return out
ds._solved=spy
rng=np.random.default_rng(3)
N=40; x=rng.weibull(2,N)*10+.2; c=(rng.random(N)<.3).astype(int); Z=rng.normal(size=(N,2)); w=rng.gamma(2,1,N)+.1; tl=np.where(rng.random(N)<.3,x*.3,0)
xint=np.column_stack([x,x]); ci=c.copy(); ii=np.arange(N)%5==0; xint[ii,1]*=1.4; ci[ii]=2
def run(lab,f):
    log.clear()
    try: m=f(); note=getattr(m,"optimizer","")
    except Exception as e: note=type(e).__name__+": "+str(e)[:70]
    print(f"{lab:38s} direct with weights apart: {sum(v>0 for v in log)}  alike: {sum(v==0 for v in log)}  {note}")
D=["Weibull","Gumbel","GumbelLEV","Gompertz","Normal","LogNormal","GeneralizedGamma","ExpoWeibull","Gamma","InverseGaussian","BirnbaumSaunders","Exponential","LogLogistic"]
for n in D:
    F=getattr(sp,n); cc=-c if n=="GumbelLEV" else c
    run(n,lambda:F.fit(x,cc,w=w))
    run(n+" tl",lambda:F.fit(x,cc,w=w,tl=tl))
    run(n+" intervals",lambda:F.fit(xint,ci,w=w))
    for kw in(dict(offset=True),dict(lfp=True),dict(zi=True)):
        run(n+str(kw),lambda:F.fit(np.append(x,0.) if "zi" in kw else x,np.append(cc,0) if "zi" in kw else cc,w=np.append(w,1.) if "zi" in kw else w,**kw))
    if n in("Weibull","Normal"):
        run(n+" fixed",lambda:F.fit(x,c,w=w,fixed={F.param_names[1]:2.}))
        m=F.fit(x,c,w=w)
        run(n+" bootstrap",lambda:m.cb([3.,5.],method="bootstrap",n_boot=25,seed=1))
        run(n+" count_optima",lambda:m.count_optima()); run(n+" check",lambda:m.maximum_check())
        for how in("MPS","MOM","MPP","MSE"): run(n+how,lambda:F.fit(x,w=w,how=how))
        run(n+" from data",lambda:F.fit(sp.SurpyvalData(x,c,w=w)))
        run(n+" fit_bayes",lambda:F.fit_bayes(sp.SurpyvalData(x,c,w=w)))
class Mine(type(sp.Weibull)): pass
run("a user's class",lambda:Mine("Mine").fit(x,c,w=w))
for a in dir(sp):
    o=getattr(sp,a)
    f=getattr(o,"fit",None)
    if f is None: continue
    try: ps=inspect.signature(f).parameters
    except Exception: continue
    if "Z" in ps and "w" in ps and any(a.startswith(q) for q in("Weibull","Normal","LogNormal","Gompertz","Gumbel","RoystonParmar","CoxPH","FineGray","Aalen")):
        kw={"penalizer":.1} if "penalizer" in ps and "Pen" in a else {}
        run(a,lambda:o.fit(x,Z,c=c,w=w,**kw))
fn=[a for a in dir(sp) if "Risk" in a or "Mixture" in a or "Renewal" in a or "Semi" in a or "Markov" in a]
for a in fn:
    o=getattr(sp,a)
    if hasattr(o,"fit"):
        ps=inspect.signature(o.fit).parameters; print("   ",a,"takes w" if "w" in ps else "no w")
