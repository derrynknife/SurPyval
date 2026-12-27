# Units withdrawn before anything happened say nothing: a bound that narrows with their number counts them as if they had told.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, signal
from surpyval import recurrent as rc, multivariate as mv
inf=np.inf
class TO(BaseException): pass
def boom(*a): raise TO()
signal.signal(signal.SIGALRM,boom)
g=np.random.default_rng(11); n=40; life=9*g.weibull(2.,n)+1.2; lo=np.floor(life); X=np.column_stack([lo,lo+1]); X=np.where(X<1,1.01,X); c=np.full(n,2); run=np.arange(n)%5==0; X[run]=np.column_stack([life[run]]*2); c[run]=1
Z=g.integers(0,2,n).astype(float)[:,None]; e=np.array([None if r else "ab"[j%2] for j,r in enumerate(run)],object)
def add(k,at=1.):
    if not k: return dict(x=X,c=c,n=np.ones(n,int)),Z,e
    return dict(x=np.vstack([X,[[at,at]]*2]),c=np.r_[c,1,1],n=np.r_[np.ones(n,int),k//2,k//2]),np.vstack([Z,[[0.],[1.]]]),np.r_[e,np.array([None,None],object)]
def W(v):
    v=np.asarray(v,float); return round(float(np.nanmean(np.ptp(v.reshape(-1,2),axis=1))),4)
def go(t,f):
    r=[]
    for k in(0,20,300):
        signal.alarm(60)
        try: r.append(f(k))
        except TO: r.append("time")
        except Exception as q: r.append(type(q).__name__+": "+str(q)[:110])
        signal.alarm(0)
    print(t,"| widths with 0, 20, 300 withdrawn:",r,flush=True)
T=[5.,8.]; tb=lambda k:sp.Turnbull.fit(**add(k)[0])
go("Turnbull cb sf",lambda k:W(tb(k).cb(T)))
go("Turnbull cb Hf",lambda k:W(tb(k).cb(T,on="Hf")))
go("Turnbull cb bootstrap",lambda k:W(tb(k).cb(T,method="bootstrap",n_boot=60,random_state=1)))
go("Turnbull median_cb",lambda k:W(tb(k).median_cb()))
go("Turnbull quantile_cb",lambda k:W(tb(k).quantile_cb(.3)))
go("Turnbull mean_cb",lambda k:W(tb(k).mean_cb()))
go("Turnbull rmst",lambda k:round(float(tb(k).rmst(8.)["se"]),4) if "se" in tb(k).rmst(8.) else tb(k).rmst(8.))
go("Turnbull cs_cb",lambda k:W(tb(k).cs_cb(2.,5.)))
go("Turnbull band",lambda k:W(np.asarray(tb(k).band(x=T) if 0 else tb(k).band().__dict__.get("lower",0))) )
go("Competing risks with ranges, cb",lambda k:W(sp.CompetingRisks.fit(add(k)[0]["x"],add(k)[2],c=add(k)[0]["c"],n=add(k)[0]["n"]).cb(T,"a")))
go("  the same, bootstrap",lambda k:W(sp.CompetingRisks.fit(add(k)[0]["x"],add(k)[2],c=add(k)[0]["c"],n=add(k)[0]["n"]).cb(T,"a",method="bootstrap",n_boot=30,random_state=1)))
for nm in("IntervalCoxPH","CoxPH"):
    F=getattr(sp,nm); fit=lambda k:F.fit(add(k)[0]["x"],add(k)[1],c=add(k)[0]["c"],n=add(k)[0]["n"])
    go(nm+" standard errors",lambda k:np.round(np.ravel(fit(k).standard_errors()),4).tolist()); go(nm+" cb",lambda k:W(fit(k).cb(T,np.array([[1.]])))); go(nm+" param_cb",lambda k:W(fit(k).param_cb("coef_0")))
go("ProportionalOdds with ranges",lambda k:np.round(np.ravel(sp.ProportionalOdds.fit(add(k)[0]["x"],add(k)[1],c=add(k)[0]["c"],n=add(k)[0]["n"]).standard_errors()),4).tolist())
go("interval_logrank statistic",lambda k:round(float(sp.interval_logrank(add(k)[0]["x"],add(k)[1][:,0],c=add(k)[0]["c"],n=add(k)[0]["n"]).statistic),5))
go("Turnbull to_xrd r",lambda k:np.round(np.asarray(sp.SurpyvalData(**add(k)[0]).to_xrd()[1])[2:4],2).tolist())
