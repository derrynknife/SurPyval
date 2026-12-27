from sweep import *
from s3h import *
import surpyval as sp,sys
from surpyval import ml
P=sys.argv[1]; T=np.array([2.,3,4,5,6,8,10,12])
N=lambda f:(lambda d:(lambda m:(m,nums(m),None,None))(f(d)))
if P=="tree":
    for kind_ in("weibull","exponential","turnbull","kaplan-meier","nelson-aalen","non-parametric"):
        for sel in("greedy","conditional"):
            for rule in("searched","random"):
                for kind in("L","R"):
                    A,B,Z=rows(kind,n=60); A={k:v for k,v in A.items()}
                    def f(d):
                        m=ml.SurvivalTree.fit(Z=Z,random_state=3,kind=kind_,selection=sel,splitrule=rule,**d); return m,np.r_[[np.ravel(m.sf(T,np.array(z))) for z in([0.,0.],[1.,-1.],[0,1.])]].ravel(),None,None
                    both(f"SurvivalTree kind={kind_} {sel} {rule}",kind,f,A,B)
    A,B,Z=rows("L",n=60)
    for ot in("oob",):
        def f(d):
            m=ml.RandomSurvivalForest.fit(Z=Z,random_state=3,n_trees=15,**d); v=[]
            for q in dir(m):
                if q.startswith("oob") or "importance" in q:
                    try: w=getattr(m,q); w=w() if callable(w) else w; v.append(np.ravel(np.asarray(w,float)))
                    except Exception as e: pass
            return m,np.concatenate(v) if v else np.array([]),None,None
        both("RandomSurvivalForest oob",'L',f,A,B)
if P=="cr":
    E_=lambda c:np.array([None if q==1 else "ab"[i%2] for i,q in enumerate(c)],object)
    A,B,Z=rows("L",n=60)
    for d_ in("Weibull","LogNormal","Exponential","Gamma"):
        def f(d): m=sp.ParametricCompetingRisks.fit(**d,e=E_(d["c"]),dist=getattr(sp,d_)); return m,np.r_[nums(m),np.ravel([m.cif(T,q) for q in "ab"]) if hasattr(m,"cif") else []],None,None
        both(f"ParametricCompetingRisks({d_})","L",f,A,B)
    for h in("MPS","MSE","MPP"): both("ParametricCompetingRisks how="+h,"L",lambda d:(lambda m:(m,nums(m),None,None))(sp.ParametricCompetingRisks.fit(**d,e=E_(d["c"]),how=h)),A,B)
    for nm in("CompetingRisks","FineGray","CompetingRisksProportionalHazards","CompetingRisksFrailty","ParametricCompetingRisksRegression"):
        kw={} if nm=="CompetingRisks" else dict(Z=Z[:,:1]); kw.update(dict(groups=np.arange(60)%6) if "Frailty" in nm else {})
        both(nm,"L",lambda d:(lambda m:(m,nums(m,1),None,None))(getattr(sp,nm).fit(**d,**kw,e=E_(d["c"]))),A,B)
    un=lambda c:np.array([None if q==1 or i%5==0 and q!=0 else "ab"[i%2] for i,q in enumerate(c)],object)
    both("ParametricCompetingRisks, some causes unknown","L",lambda d:(lambda m:(m,nums(m),None,None))(sp.ParametricCompetingRisks.fit(**d,e=un(d["c"]))),A,B)
    both("ParametricCompetingRisksRegression, some causes unknown","L",lambda d:(lambda m:(m,nums(m),None,None))(sp.ParametricCompetingRisksRegression.fit(**d,Z=Z[:,:1],e=un(d["c"]))),A,B)
if P=="misc":
    A,B,Z=rows("L",n=40); n=40
    for d_ in("Weibull","LogNormal","Exponential","Gamma","LogLogistic"):
        both(f"ServiceAgeing({d_})","L",N(lambda d:sp.ServiceAgeing(getattr(sp,d_)).fit(**d,services=[[1.0] if i%2 else [] for i in range(n)])),A,B)
        x=B["x"]; r=1+.3*np.sin(np.arange(n)); 
        both(f"Equivalence({d_})","L",N(lambda d:sp.Equivalence(getattr(sp,d_)).fit(d["x"],sp.SecondaryClock((d["x"].T*r).T,tl=np.where(np.isfinite(d["tl"]),d["tl"]*r,d["tl"])),c=d["c"],tl=d["tl"])),A,B)
    for kind in("L","R"):
        A,B,Z=rows(kind,n=60)
        both("Hypoexponential",kind,N(lambda d:sp.Hypoexponential.fit(**d,stages=2)),A,B)
        for d_ in("Weibull","LogNormal","Gamma"): both(f"PromotionTime({d_})",kind,N(lambda d:sp.PromotionTime(getattr(sp,d_)).fit(**d)),A,B)
        # MPS and others that take one window for all
        for d_ in("Weibull","Gumbel","Exponential","Uniform","LogNormal"):
            x=A["x"]; c=np.zeros(60,int); k=np.arange(60)%4==0; c[k]=-1 if kind=="L" else 1; lo,hi=(1.0,None) if kind=="L" else (None,25.)
            X=np.column_stack([x,x]); X[k,0 if kind=="L" else 1]=1.0 if kind=="L" else 25.; cc=np.where(k,2,0); w={"tl":1.0} if kind=="L" else {"tr":25.}
            for h in("MLE","MPS","MSE","MPP","MOM"):
                for kw in({},dict(heuristic="Turnbull")) if h=="MPP" else ({},):
                    both(f"{d_} one window for all, how={h} {kw or ''}",kind,N(lambda d:getattr(sp,d_).fit(**d,how=h,**kw)),dict(x=x,c=c,**w),dict(x=X,c=cc,**w))
        both("fit_best",kind,lambda d:(lambda q:(q,np.r_[[float(v) for v in np.ravel(q.params)] if hasattr(q,"params") else [np.nan]],None,None))(sp.fit_best(**d,include=["Weibull","LogNormal","Gamma"])),A,B)
if P=="cure":
    g=np.random.default_rng(1); n=200; life=8*g.weibull(2,n)+.5; life[g.random(n)<.35]=inf; w=14.; Z=g.normal(size=(n,1)).round(2)
    x=np.round(np.minimum(life,w),2); c=(life>w).astype(int)
    for kind in("L","R"):
        tl=np.full(n,-inf);tr=np.full(n,inf);X=np.column_stack([x,x]);C=c.copy();co=c.copy(); xx=x.copy(); k=(np.arange(n)%4==0)&((c==0) if kind=="L" else (c==1))
        if kind=="L": co[k]=-1; tl[k]=np.round(x[k]*.6,2); X[k,0]=tl[k]; C[k]=2
        else: tr[k]=30.; X[k,1]=30.; C[k]=2
        w_=dict(tl=tl) if kind=="L" else dict(tr=tr)
        for F in("MixtureCure","PromotionTimeCure"):
            for d_ in("Weibull","LogNormal","Exponential","Gamma","LogLogistic"): both(f"{F}({d_}) cured units",kind,N(lambda d:getattr(sp,F)(getattr(sp,d_)).fit(d["x"],Z=Z,**{a:b for a,b in d.items() if a!="x"})),dict(x=x,c=co,**w_),dict(x=X,c=C,**w_))
        for F in("PromotionTime",): both(f"{F}(Weibull) cured units",kind,N(lambda d:sp.PromotionTime(sp.Weibull).fit(**d)),dict(x=x,c=co,**w_),dict(x=X,c=C,**w_))
        both("Weibull lfp cured units",kind,N(lambda d:sp.Weibull.fit(**d,lfp=True)),dict(x=x,c=co,**w_),dict(x=X,c=C,**w_)); both("CoxPH",kind,N(lambda d:sp.CoxPH.fit(d["x"],Z=Z,**{a:b for a,b in d.items() if a!="x"})),dict(x=x,c=co,**w_),dict(x=X,c=C,**w_))
        z0=np.r_[np.zeros(10),x]
        for d_ in("Weibull","Gamma"): both(f"ZeroInflated({d_}) with zeros",kind,N(lambda d:sp.ZeroInflated(getattr(sp,d_)).fit(d["x"],Z=np.vstack([Z[:10],Z]),**{a:b for a,b in d.items() if a!="x"})),dict(x=z0,c=np.r_[np.zeros(10,int),co],**{q:np.r_[np.full(10,-inf if q=="tl" else inf),v] for q,v in w_.items()}),dict(x=np.vstack([np.zeros((10,2)),X]),c=np.r_[np.zeros(10,int),C],**{q:np.r_[np.full(10,-inf if q=="tl" else inf),v] for q,v in w_.items()}))
