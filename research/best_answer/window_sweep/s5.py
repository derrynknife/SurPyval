from sweep import *
from s3h import *
import surpyval as sp,sys,pandas as pd
P=sys.argv[1]; T=np.array([2.,3,4,5,6,8,10,12])
N=lambda f,z=0:(lambda d:(lambda m:(m,nums(m,z),None,None))(f(d)))
def flat(r):
    v=[]
    def go_(o):
        if isinstance(o,dict): [go_(q) for q in o.values()]
        elif isinstance(o,pd.DataFrame): [go_(o[c]) for c in o.columns]
        elif isinstance(o,(list,tuple)) : [go_(q) for q in o]
        elif isinstance(o,(str,bytes)) or o is None: pass
        else:
            try: v.append(np.ravel(np.asarray(o,float)))
            except Exception: pass
    go_(r); return np.concatenate(v) if v else np.array([np.nan])
X_=lambda d:{a:b for a,b in d.items() if a!="x"}
if P=="bayes":
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40)
        for d_ in("Weibull","LogNormal","Exponential","Gumbel","Gamma"):
            f=getattr(sp,d_); 
            from surpyval.bayes import log_likelihood_fn
            def g(d,f=f):
                q=log_likelihood_fn(f,**d); p=f.fit(**A).params; P_=np.array([p*s for s in(1.,.9,1.2)]); return q,np.ravel(q(P_)),None,None
            both(f"log_likelihood_fn({d_})",kind,g,A,B,tol=1e-8)
            both(f"{d_}.fit_bayes",kind,lambda d:(lambda m:(m,np.r_[np.ravel(m.sf(T)),flat(m.param_cb(f.parameter_names[0]))],None,None))(f.fit_bayes(**d)),A,B)
        for tag,kw in(("lfp",dict(lfp=True)),("laplace",dict(method="laplace")),("fixed",dict(fixed={"beta":1.8}))): both("Weibull.fit_bayes "+tag,kind,lambda d:(lambda m:(m,np.ravel(m.sf(T)),None,None))(sp.Weibull.fit_bayes(**d,**kw)),A,B)
        for nm in("WeibullPH","WeibullAFT","WeibullPO","LogNormalAFT","WeibullAH","CoxPH","WeibullFrailty","RoystonParmarPH","WeibullMixtureCure","WeibullDistributional","ExponentialPH"):
            z=Z[:,:1]; kw=dict(groups=np.arange(40)%5) if "Frail" in nm else {}
            both(nm+".fit_bayes",kind,lambda d:(lambda m:(m,np.ravel(m.sf(T,np.array([[1.]]))),None,None))(getattr(sp,nm).fit_bayes(d["x"],Z=z,**X_(d),**kw)),A,B)
        for nm in("RoystonParmar","MixtureModel","KaplanMeier","Turnbull"):
            kw=dict(dist=sp.Weibull,m=2) if nm[0]=="M" else {}
            both(nm+".fit_bayes",kind,lambda d:(lambda m:(m,np.ravel(m.sf(T)),None,None))(getattr(sp,nm).fit_bayes(**d,**kw)),A,B)
        both("ParametricCompetingRisks.fit_bayes",kind,lambda d:(lambda m:(m,np.ravel(m.sf(T)) if hasattr(m,"sf") else flat(m.cif(T,"a")),None,None))(sp.ParametricCompetingRisks.fit_bayes(**d,e=[None if q==1 else "ab"[i%2] for i,q in enumerate(d["c"])])),A,B)
if P=="after":
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40); z=Z[:,:1]
        calls=dict(
          cb_wald=lambda m:m.cb(T),cb_lr=lambda m:m.cb(T[:3],method="lr"),param_lr=lambda m:m.param_cb("beta",method="lr"),boot=lambda m:m.cb(T,method="bootstrap",n_boot=40,random_state=1),
          bound_check=lambda m:[getattr(m.bound_check(),k,None) for k in("table",)]+[flat(vars(m.bound_check()))],aic=lambda m:[m.aic(),m.aic_c(),m.bic()],llat=lambda m:m.log_likelihood_at([7.,2.]),
          contour=lambda m:flat(vars(m.likelihood_contour("alpha","beta"))),coverage=lambda m:flat(m.coverage_check(n_sim=20,random_state=1).__dict__),diagnose=lambda m:flat([m.diagnose(n_boot=20,random_state=1).table]) ,plotdata=lambda m:flat(m.get_plot_data(heuristic="Turnbull")),maxcheck=lambda m:[m.maximum_check().status=="proven"],info=lambda m:m.covariance(),saved=lambda m:sp.from_dict(m.to_dict()).neg_ll(),rescaled=lambda m:m.rescale_time(24.).neg_ll())
        for k,q in calls.items(): both("Weibull "+k,kind,lambda d:(lambda m:(m,flat(q(m)),None,None))(sp.Weibull.fit(**d)),A,B,tol=2e-3)
        rc=dict(cb=lambda m:m.cb(T,np.array([[1.]])),cb_lr=lambda m:m.param_cb("coef_0",method="lr"),boot=lambda m:m.cb(T,np.array([[1.]]),method="bootstrap",n_boot=20,random_state=1),concordance=lambda m:m.concordance() if callable(m.concordance) else m.concordance,diagnose=lambda m:flat([m.diagnose(n_boot=10,random_state=1).table]),robust=lambda m:m.robust_covariance(),summary=lambda m:flat(m.summary()),bound_check=lambda m:flat(vars(m.bound_check())),lrt=lambda m:flat(m.likelihood_ratio_test()) )
        for nm in("WeibullPH","WeibullAFT"):
            for k,q in rc.items(): both(f"{nm} {k}",kind,lambda d:(lambda m:(m,flat(q(m)),None,None))(getattr(sp,nm).fit(d["x"],Z=z,**X_(d))),A,B,tol=2e-3)
        for k,q in dict(diagnose=lambda m:flat([m.diagnose().table]),cb=lambda m:m.cb(T),).items():
            both("Turnbull "+k,kind,lambda d:(lambda m:(m,flat(q(m)),None,None))(sp.Turnbull.fit(**d)),A,B)
            both("CoxPH "+k,kind,lambda d:(lambda m:(m,flat(q(m) if k=="diagnose" else m.param_cb("coef_0")),None,None))(sp.CoxPH.fit(d["x"],Z=z,**X_(d))),A,B)
        both("d_calibration(model)",kind,lambda d:(None,flat(vars(sp.d_calibration(model=sp.Weibull.fit(**d)))),None,None),A,B)
        both("d_calibration(x, F)",kind,lambda d:(None,flat(vars(sp.d_calibration(d["x"],c=d["c"],model=sp.Weibull.from_params([9,2.])))),None,None),A,B)
if P=="multi":
    from surpyval.multistate import ParametricMultiState
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40); 
        def f(d,**kw):
            c=d["c"]; e=np.array([None if q==1 else "dead" for q in c],object); y=d["x"]; k={}
            if (c==-1).any(): raise ValueError("no c argument: left censored spells cannot be said")
            if y.ndim==2: k=dict(xl=y[:,0],xr=y[:,1]); y=None
            return sp.ParametricMultiState.fit(y,e,np.array(["up"]*40,object),tl=np.where(np.isfinite(d.get("tl",np.zeros(40))),d.get("tl",np.zeros(40)),0),**({"tr":d["tr"]} if "tr" in d else {}),dist=sp.Weibull,**k)
        both("ParametricMultiState",kind,N(f),A,B)
        if kind=="R":
            for clock in("forward","reset"):
                try:
                    c=A["c"]; e=np.array([None if q==1 else "dead" for q in c],object); tl=np.where(np.isfinite(A["tl"]),A["tl"],0)
                    m=sp.ParametricMultiState.fit(A["x"],e,np.array(["up"]*40,object),tl=tl,tr=A["tr"],dist=sp.Weibull,clock=clock); w=sp.Weibull.fit(**A) ; print(clock,"MULTI",m.params if hasattr(m,"params") else m, "Weibull",w.params,-w.neg_ll(),getattr(m,"neg_ll",lambda:0)())
                except Exception as ex: print("MULTI",clock,repr(ex)[:300])
