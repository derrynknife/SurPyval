import pickle,numpy as np,warnings,surpyval as sp; from scipy.stats import chi2; from scipy.optimize import minimize_scalar; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
f=F.ll_far_out; mode=[1]; F.ll_far_out=lambda *a: f(*a) if mode[0] else None
for s in (29,17):
    O,_=pickle.load(open("../wv7_%d.pkl"%(s%4),"rb")); (nm,kw,y),((v,*_),(w,*_))=O[s]; D=getattr(sp,nm); al=[.05,.2,.01][s%3]; crit=chi2.ppf(1-al,1); d=sp.SurpyvalData(y,c=kw["c"],t=np.c_[np.full(len(y),kw.get("tl",-np.inf)),np.full(len(y),kw["tr"])])
    for md in(1,0):
        mode[0]=md; m=D.fit(y,**kw); P=[v,w][1-md]["params"]; nll=lambda mu,sg: float(D._neg_ll_func(d,mu,sg,0.,0.,1.))
        print("road","new" if md else "old","refit",m.params,m.maximum,"nll here",nll(*m.params),"at the other fit",nll(*w["params"]),nll(*v["params"]))
        for a in (al,):
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter("always"); print("  bound",m.param_cb("sigma",alpha_ci=a,method="lr"),[str(i.message)[:700] for i in W])
    mode[0]=1; best=min(nll(*v["params"]),nll(*w["params"]))
    for sg in sorted({v["sigma"][0],w["sigma"][0],2.,2.2,2.6,3.,3.5,.52,.53}):
        g=np.r_[-np.logspace(7,1.5,200),np.linspace(-30,40,281),np.logspace(1.7,4,60)]; z=np.array([nll(q,sg) for q in g]); i=int(np.nanargmin(z)); r=minimize_scalar(lambda q:nll(q,sg),bounds=(g[max(i-1,0)],g[min(i+1,len(g)-1)]),method="bounded",options=dict(xatol=1e-9)); print("  sigma",sg,"best mu",r.x,"deviance",2*(r.fun-best),"crit",crit)
