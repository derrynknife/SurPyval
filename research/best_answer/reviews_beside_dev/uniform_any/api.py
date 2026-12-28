"""What a user can ask of the fit, on both heads"""
import warnings,pickle,json,copy,threading,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
def say(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=f(); v=str(v).replace("\n"," ")[:330]
        except Exception as e: v="!"+type(e).__name__+": "+str(e)[:330]
    print("%-22s"%n,v,"| warns" if W else "",[str(w.message)[:110] for w in W][:2] or "",flush=True)
U=sp.Uniform; X,Cc=[3,5,9,12,7],[0,0,0,1,-1]
try: M=U.fit(X,Cc)
except Exception as e: print("fit",repr(e)[:100]); M=None
if M is not None:
    say("repr",lambda:M); say("sf",lambda:(M.sf([4,14]),M.qf(.5),M.mean(),M.std(),M.var(),M.random(2,random_state=1)))
    for k,f in dict(cb=lambda m:m.cb([4.],method=m),param_cb=lambda m:M.param_cb("b",method=m),quantile_cb=lambda m:M.quantile_cb(.1,method=m),mean_cb=lambda m:M.mean_cb(method=m)).items():
        for m in ("wald","lr","bootstrap","bca","exact"): say(k+" "+m,(lambda k=k,m=m:getattr(M,k)(*{"cb":([4.],),"param_cb":("b",),"quantile_cb":(.1,),"mean_cb":()}[k],method=m)))
    for a in ("covariance","standard_errors","summary","aic","bic","aic_c","neg_ll","maximum_check","hess_inv","se","residuals","goodness_of_fit","maximum_exists","solution","optima","bootstrap","param_cov","rmst_cb","cs_cb","std_error"):
        if hasattr(M,a): say(a,lambda a=a:(lambda v:v() if callable(v) else v)(getattr(M,a)))
    say("compare",lambda:M.compare_optima() if hasattr(M,"compare_optima") else M.solution.compare([4.]) if hasattr(M.solution,"compare") else "none")
    say("plot",lambda:M.plot()); say("plot data",lambda:list(M.get_plot_data()))
    say("cs",lambda:M.cs([1.],5.)); 
    for nm,R in (("pickle",lambda:pickle.loads(pickle.dumps(M))),("dict",lambda:sp.from_dict(json.loads(json.dumps(M.to_dict())))),("copy",lambda:copy.deepcopy(M)),("dict+data",lambda:sp.from_dict(json.loads(json.dumps(M.to_dict(with_data=True)))))):
        def g(R=R): N=R(); out=[N.params,N.maximum,N.maximum_gap,N.optimizer]; 
        try: N=R()
        except Exception as e: print(nm,repr(e)[:200]); continue
        say(nm,lambda:(N.params,N.maximum,N.maximum_gap,N.optimizer)); say(nm+" exists",lambda:N.maximum_exists); say(nm+" cb",lambda:N.cb([4.])); say(nm+" lr",lambda:N.cb([4.],method="lr")); say(nm+" check",lambda:N.maximum_check()); say(nm+" optima",lambda:N.solution.optima); say(nm+" cov",lambda:N.covariance())
say("weights w",lambda:U.fit(X,Cc,w=[.5,1.2,1,2,1])); say("w cb",lambda:U.fit(X,Cc,w=[.5,1.2,1,2,1]).cb([4.]))
say("fit data",lambda:U._fit_from_surpyval_data(sp.SurpyvalData(X,c=Cc)).params); say("from data",lambda:U.fit(sp.SurpyvalData(X,c=Cc)).params if False else U.fit_from_surpyval_data(sp.SurpyvalData(X,c=Cc)).params)
import pandas as pd; say("df",lambda:U.fit_from_df(pd.DataFrame(dict(x=X,c=Cc)),x="x",c="c").params); say("unit",lambda:U.fit(X,Cc,unit="hours"))
say("fsr",lambda:U.fit_from_fsli(f=[3,5,9],s=[12]).params if hasattr(U,"fit_from_fsli") else "-"); say("ff",lambda:U.fit_from_ff(X,X))
say("init",lambda:U.fit(X,Cc,init=[2,20]).params); say("solve",lambda:U.fit(X,Cc,solve=True)); say("turnbull",lambda:U.fit(X,Cc,turnbull_estimator="Kaplan-Meier").params); say("hr",lambda:U.fit(X,Cc,hr=2.).params)
say("bayes",lambda:U.fit_bayes(X,Cc))
for k in ("lfp","zi","offset"): say(k,lambda:U.fit(X,Cc,**{k:True}))
for h in ("MPS","MSE","MPP","MOM","MLE"): say(h,lambda:U.fit(X,Cc,how=h))
class Own(type(U)): pass
own=Own.__new__(Own); own.__dict__.update(U.__dict__); say("own class",lambda:own.fit(X,Cc))
class Own2(type(U)):
    def log_sf(self,x,*p): return super().log_sf(x,*p)
o2=Own2.__new__(Own2); o2.__dict__.update(U.__dict__); say("own class, own sf",lambda:o2.fit(X,Cc))
say("fit_best",lambda:sp.fit_best(X,Cc)); say("fit_best incl",lambda:sp.fit_best(X,Cc,include=["Uniform","Weibull"])); say("fit_best only",lambda:sp.fit_best(X,Cc,include=["Uniform"])); say("fit_best plain",lambda:sp.fit_best([3,5,9,12],include=["Uniform","Weibull"]))
r=np.random.default_rng(1); z=r.normal(size=(30,1)); x=r.uniform(1,9,30); c=(r.uniform(size=30)<.3).astype(int)
for n,f in dict(PH=lambda:sp.PH(U).fit(x,z,c=c),AFT=lambda:sp.AFT(U).fit(x,z,c=c),PO=lambda:sp.PO(U).fit(x,z,c=c),mix=lambda:sp.MixtureModel(dist=U,m=2).fit(x,c),cr=lambda:sp.ParametricCompetingRisks.fit(x,e=np.where(c==0,"a",None),c=c,dist=U),lfpd=lambda:sp.PromotionTime(U).fit(x,c) if hasattr(sp,"PromotionTime") else "-",dist=lambda:sp.Distributional(U).fit(x,z,c=c),copula=lambda:"-").items(): say(n,f)
say("far 1e9",lambda:U.fit(np.array(X)+1e9,Cc).params-1e9); say("far 1e15",lambda:U.fit(np.array(X)+1e15,Cc).params-1e15); say("inf xr",lambda:U.fit(xl=[3,5,9,12],xr=[3,5,9,1e18]).params); say("nan",lambda:U.fit([3,np.nan,9],[0,1,1])); say("1e300",lambda:U.fit(np.array(X)*1e300/20,Cc).params/1e300); say("1e-300",lambda:U.fit(np.array(X)*1e-305,Cc).params/1e-305); say("n 0",lambda:U.fit(X,Cc,n=[1,1,1,0,1]).params); say("n 1e12",lambda:U.fit(X,Cc,n=[10**12]*5).params)
