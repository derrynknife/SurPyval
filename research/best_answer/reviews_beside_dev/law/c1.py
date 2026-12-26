from shift import *; import time
from surpyval.recurrent import HPP
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter as PF
print("names that are no attribute:",[(k,getattr(sp,k).name) for k in dir(sp) if isinstance(getattr(sp,k),PF) and not isinstance(getattr(sp,getattr(sp,k).name,None),PF)])
def q(m):
    for a in ("cb","quantile"): pass
    return [np.round(np.ravel(v),5).tolist() for v in (m.sf([5.,10.]),m.params_cb() if hasattr(m,"params_cb") else m.param_cb(m.dist.param_names[0] if hasattr(m,"dist") else "lambda"))]
n8=X[:8]
for nm,cn in (("Mine","Mine"),("Exponential","Exponential_"),("Exponential","Exponential")):
    D=shifted("Exponential",F["Exponential"][0],cname=cn,iname=nm); pr={list(D.parameter_names)[0]:sp.Gamma.from_params([2.,30.])}
    try: m=D.fit_bayes(n8,priors=pr); print(nm,cn,D.name,type(m).__name__,getattr(m,"engine",getattr(m,"method",None)),[k for k in ("param_cb",) if hasattr(m,k)],np.round(np.ravel(m.sf([5.,10.])),6))
    except Exception as e: print(nm,"!",type(e).__name__,str(e)[:160])
# truth of the posterior by integration
r=np.linspace(1e-7,1.5,400001); from scipy.stats import gamma; lp=gamma.logpdf(r,2,scale=1/30.)+len(n8)*np.log(r+.02)-(r+.02)*n8.sum(); w=np.exp(lp-lp.max()); print("by integration",[round(float((w*np.exp(-(r+.02)*t)).sum()/w.sum()),6) for t in (5,10)])
H=type("MyHPP",(type(HPP),),{"note":1})(); XR=np.concatenate([np.sort(np.round(np.random.default_rng(k).random(7)**.8*60,1)).tolist()+[60.] for k in range(3)]); I=np.repeat(np.arange(3),8); CC=np.tile([0]*7+[1],3)
pn=HPP.fit(XR,I,CC); 
for h in (HPP,H):
    try: b=h.fit_bayes(XR,I,CC,priors={"lambda":sp.Gamma.from_params([2.,30.])}); print("HPP bayes",np.round(np.ravel(b.cif([10.,30.])),5))
    except Exception as e: print("!",str(e)[:200])
print("exact:",end=" ")
for D in (sp.Exponential,shifted("Exponential",F["Exponential"][0],cname="Exponential",iname="Exponential")):
    m=D.fit(X)
    try: print(np.round(np.ravel(m.cb([5.],on="sf",method="exact")),4),end=" ")
    except Exception as e: print("refuses:",str(e)[:100])
for k in ("Exponential","Normal","Weibull"):
    f=getattr(sp,k); f.fit(X); best=min((lambda t:([f.fit(X) for _ in range(60)],time.perf_counter()-t)[1])(time.perf_counter()) for _ in range(5)); m=f.fit(X); b2=min((lambda t:([m.cb([5.],on="sf") for _ in range(60)],time.perf_counter()-t)[1])(time.perf_counter()) for _ in range(5)); print(k,"ms a fit %.3f, a bound %.3f"%(best/60*1e3,b2/60*1e3))
