"""What is asked of a fitted Weibull regression, by two versions: every public method that takes no more than the arguments here. One line each, rounded."""
import numpy as np,surpyval as sp,warnings,pickle,inspect,sys,pandas as pd
r=np.random.default_rng(5); n=40; Z=np.c_[r.normal(size=n),r.integers(0,2,n)]; b=r.weibull(1.6,n)*10*np.exp(-.4*Z[:,0]); e=r.uniform(4,25,n); x=np.round(np.minimum(b,e),2); c=(b>e)*1; g=np.arange(n)%8; w=np.round(r.uniform(.5,2,n),2)
def show(v,d=5):
    if isinstance(v,(tuple,list)): return [show(q,d) for q in v]
    if isinstance(v,dict): return {str(k):show(q,d) for k,q in v.items()}
    if isinstance(v,pd.DataFrame): return show(v.to_dict("list"),d)
    if isinstance(v,(float,int,np.ndarray,np.floating)):
        try: return [float("%.*g"%(d,q)) for q in np.ravel(np.asarray(v,float))]
        except Exception: pass
    return " ".join(str(v).split())[:1500]
def ask(nm,f):
    with warnings.catch_warnings(record=True) as q:
        warnings.simplefilter("always")
        try: o=show(f())
        except Exception as z: o=type(z).__name__+": "+str(z)[:200]
    print(nm,"|",o,"|",sorted({str(i.message)[:150] for i in q}),flush=True)
z0=[.3,1.]; Z2=[-.5,0.]; T=[2.,6.,12.]
for nm,F in (("PH",sp.WeibullPH),("AFT",sp.WeibullAFT)):
  for kn,kw in (("",{}),("w",dict(w=w)),("center",dict(center=True))):
    m=F.fit(x,Z,c=c,**kw); P=nm+" "+kn+" "
    ask(P+"label",lambda:[m.maximum,m.neg_ll()]); ask(P+"other_peaks",lambda:str(m.other_peaks)); ask(P+"exists",lambda:m.maximum_exists); ask(P+"maximum_check",lambda:m.maximum_check().status)
    for a in ("aic","bic","aic_c","covariance","standard_errors","p_values","summary","wald_test","lr_test","score_test","diagnose","residuals","bound_check","param_cb","concordance","robust_covariance","information_criteria","__repr__","gof"):
        if hasattr(m,a) and a!="param_cb": ask(P+a,lambda:getattr(m,a)() if callable(getattr(m,a)) else getattr(m,a))
    for meth in ("wald","lr","bootstrap","bca","jackknife"):
        extra=dict(n_boot=30,random_state=1) if meth in("bootstrap","bca") else {}
        for p in ("beta","coef_0"): ask(P+"param_cb "+meth+p,lambda:m.param_cb(p,method=meth,**extra))
        ask(P+"cb "+meth,lambda:m.cb(T,z0,method=meth,**extra))
    for a in ("sf","ff","df","hf","Hf"): ask(P+a,lambda:getattr(m,a)(T,z0))
    for a in ("mean","quantile","qf"):
        if hasattr(m,a): ask(P+a,lambda:getattr(m,a)(*([.1] if a!="mean" else []),z0))
    ask(P+"robust groups",lambda:m.standard_errors(robust=True,groups=g)); ask(P+"dict",lambda:type(m).from_dict(m.to_dict()).covariance()); ask(P+"pickle",lambda:pickle.loads(pickle.dumps(m)).standard_errors())
    ask(P+"other res",lambda:sorted(k for k in m.res.keys()) ); ask(P+"random",lambda:m.random(3,z0,random_state=1))
df=pd.DataFrame(dict(t=x,c=c,a=Z[:,0],b=Z[:,1])); ask("df",lambda:sp.WeibullPH.fit_from_df(df,x_col="t",c_col="c",formula="a+C(b)").params)
for i in ([5,1,0,0],[5,1],[np.nan]*4,[-1,1,0,0],[5,1,0,0,0],[5,1,900,900]): ask("init "+str(i),lambda:sp.WeibullPH.fit(x,Z,c=c,init=i).params)
ev=np.where(c==1,None,np.where(r.random(n)<.5,"a","b"))
from surpyval import ParametricCompetingRisksRegression as R
ask("CR",lambda:R.fit(x,Z,ev).params if hasattr(R.fit(x,Z,ev),"params") else str(R.fit(x,Z,ev)))
ask("discrete zero",lambda:sp.WeibullPH.fit(np.r_[0.,x],np.r_[[[0,0]],Z],c=np.r_[1,c]).params); ask("zero failed",lambda:sp.WeibullPH.fit(np.r_[0.,x],np.r_[[[0,0]],Z],c=np.r_[0,c]).params)
