"""What a user can ask of the fit, on both heads"""
import warnings,pickle,json,copy,threading,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
def say(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=f(); v=str(v).replace("\n"," ")[:330]
        except Exception as e: v="!"+type(e).__name__+": "+str(e)[:330]
    print("%-22s"%n,v,"| warns" if W else "",[str(w.message)[:110] for w in W][:2] or "",flush=True)
U=sp.Uniform; X,Cc=[3,5,9,12,7],[0,0,0,1,-1]
say("fit_best",lambda:sp.fit_best(X,Cc)); say("fit_best incl",lambda:sp.fit_best(X,Cc,include=["Uniform","Weibull"])); say("fit_best only",lambda:sp.fit_best(X,Cc,include=["Uniform"])); say("fit_best plain",lambda:sp.fit_best([3,5,9,12],include=["Uniform","Weibull"]))
r=np.random.default_rng(1); z=r.normal(size=(30,1)); x=r.uniform(1,9,30); c=(r.uniform(size=30)<.3).astype(int)
for n,f in dict(PH=lambda:sp.PH(U).fit(x,z,c=c),AFT=lambda:sp.AFT(U).fit(x,z,c=c),PO=lambda:sp.PO(U).fit(x,z,c=c),mix=lambda:sp.MixtureModel(dist=U,m=2).fit(x,c),cr=lambda:sp.ParametricCompetingRisks.fit(x,e=np.where(c==0,"a",None),c=c,dist=U),lfpd=lambda:sp.PromotionTime(U).fit(x,c) if hasattr(sp,"PromotionTime") else "-",dist=lambda:sp.Distributional(U).fit(x,z,c=c),copula=lambda:"-").items(): say(n,f)
say("far 1e9",lambda:U.fit(np.array(X)+1e9,Cc).params-1e9); say("far 1e15",lambda:U.fit(np.array(X)+1e15,Cc).params-1e15); say("inf xr",lambda:U.fit(xl=[3,5,9,12],xr=[3,5,9,1e18]).params); say("nan",lambda:U.fit([3,np.nan,9],[0,1,1])); say("1e300",lambda:U.fit(np.array(X)*1e300/20,Cc).params/1e300); say("1e-300",lambda:U.fit(np.array(X)*1e-305,Cc).params/1e-305); say("n 0",lambda:U.fit(X,Cc,n=[1,1,1,0,1]).params); say("n 1e12",lambda:U.fit(X,Cc,n=[10**12]*5).params)

say("w warn failures alone",lambda:U.fit([3,5,9,12,7],w=[.5,1.2,1,2,1])); say("weibull plot",lambda:sp.Weibull.fit(X,Cc).plot()); say("hr",lambda:U.fit(X,Cc,hr=2.).params)
