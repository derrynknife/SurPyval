from sweep import *
import surpyval as sp,sys,inspect
G=np.array([2.,3,4,5,6,8,10,12])
def curve(m,z=None):
    for a in((G,),(G,np.zeros((1,z)) if z else None),(G,np.zeros(z) if z else None)):
        try:
            v=np.ravel(np.asarray(m.sf(*a),float))
            return v
        except Exception: pass
    return np.array([])
def nums(m,z=0):
    v=[]
    for q in("params","beta","coef","coefficients","theta","neg_ll","log_likelihood","log_lik"):
        w=getattr(m,q,None)
        if w is None: continue
        try: w=w() if callable(w) else w; v.append(np.ravel(np.asarray(w,float)))
        except Exception: pass
    v.append(curve(m,z)); return np.concatenate(v) if v else np.array([])
def takes(f,d):
    s=inspect.signature(f).parameters; return [k for k in d if k not in s]
def go(name,f,z=0,kinds=("L","R"),mk=None,extra=lambda n:{},tol=3e-3,**r):
    for kind in kinds:
        A,B,Z=rows(kind,**r); n=len(A["c"]); e=extra(n) if not z else {**extra(n),"Z":Z[:,:z]}
        miss=takes(f,A)
        if miss: say(name,kind,"no arg",f"takes no {','.join(miss)}"); continue
        both(name,kind,lambda d:(lambda m:(m,nums(m,z),None,None))(f(**d,**e,**(mk or {}))),A,B,tol)
C=lambda n:np.array([["a","b","b"][i%3] for i in range(n)],object)
P=sys.argv[1]
if P=="np":
    for nm in("KaplanMeier","NelsonAalen","FlemingHarrington","Turnbull"):
        go(nm,getattr(sp,nm).fit); 
        for h in("Kaplan-Meier","Nelson-Aalen"):
            if nm=="Turnbull": go(nm+" "+h,sp.Turnbull.fit,mk=dict(turnbull_estimator=h))
    go("RoystonParmar",sp.RoystonParmar.fit); go("RoystonParmar odds",sp.RoystonParmar.fit,mk=dict(scale="odds"))
    go("DiscreteTimeRegression",sp.DiscreteTimeRegression.fit,z=1,disc=True); 
    go("DiscreteTimeRegression logit",sp.DiscreteTimeRegression.fit,z=1,disc=True,mk=dict(link="logit",baseline="linear"))
    go("life_table",lambda x,c=None,n=None,tl=None:type("m",(),dict(params=np.ravel(sp.life_table(x,c=c,n=n,tl=tl).select_dtypes("number").to_numpy())))())
    for nm in("logrank","interval_logrank"):
        f=getattr(sp,nm)
        for kind in("L","R"):
            A,B,Z=rows(kind); miss=takes(f,A)
            if miss: say(nm,kind,"no arg",str(miss)); continue
            both(nm,kind,lambda d:(lambda q:(q,[getattr(q,"statistic",np.nan),getattr(q,"p_value",np.nan)] if not isinstance(q,dict) else [v for v in q.values() if np.isscalar(v) and not isinstance(v,str)],None,None))(f(**d,Z=Z[:,0])),A,B)
    for nm in("person_years","pseudo_survival"):
        f=getattr(sp,nm)
        for kind in("L",):
            A,B,Z=rows(kind); both(nm,kind,lambda d:(lambda q:(q,np.ravel(q) if nm[0:2]=="ps" else [q.table.select_dtypes("number").sum().sum() if hasattr(q,"table") else np.nan],None,None))(f(**d,**({"t":[4,8]} if nm[:2]=="ps" else {}))),A,B)
    go("ChangePoint",sp.ChangePoint(sp.Weibull).fit if False else (lambda **k:sp.ChangePoint.fit(**k)),kinds=())
    from surpyval import ml
    for nm in("SurvivalTree","RandomSurvivalForest"):
        c=getattr(ml,nm)
        for kind in("L","R"):
            A,B,Z=rows(kind,n=60)
            both("ml."+nm,kind,lambda d:(lambda m:(m,np.ravel(m.sf(G,np.array([0.,0.]))),None,None))(c.fit(Z=Z,**d,**({"n_trees":5,"random_state":1} if nm[0]=="R" else {}))),A,B)
if P=="semi":
    for nm in("CoxPH","IntervalCoxPH","CoxAalen","AalenAdditive","AdditiveHazards","BuckleyJames","RankAFT","QuantileRegression","ProportionalOdds","CoxFrailty","CoxMixedEffects"):
        f=getattr(sp,nm).fit; go(nm,f,z=1,extra=(lambda n:{"groups":np.arange(n)%6}) if nm in("CoxFrailty","CoxMixedEffects") else (lambda n:{}))
    go("CoxPH w=",sp.CoxPH.fit,z=1,extra=lambda n:dict(w=np.linspace(.5,1.5,n)))
if P=="cr":
    for nm in("CompetingRisks","ParametricCompetingRisks"): go(nm,getattr(sp,nm).fit,extra=lambda n:dict(e=C(n)))
    for d in("LogNormal","Exponential","Gamma"): go(f"ParametricCompetingRisks({d})",sp.ParametricCompetingRisks.fit,extra=lambda n:dict(e=C(n)),mk=dict(dist=getattr(sp,d)))
    for h in("MPS","MSE","MPP"): go("ParametricCompetingRisks how="+h,sp.ParametricCompetingRisks.fit,extra=lambda n:dict(e=C(n)),mk=dict(how=h))
    for nm in("FineGray","CompetingRisksProportionalHazards","ParametricCompetingRisksRegression","DiscreteTimeCompetingRisks","CompetingRisksFrailty"):
        go(nm,getattr(sp,nm).fit,z=1,extra=lambda n:dict(e=C(n),**({"groups":np.arange(n)%6} if "Frailty" in nm else {})),disc=nm[0]=="D")
    go("CompetingRisksProportionalHazards Fine-Gray",sp.CompetingRisksProportionalHazards.fit,z=1,extra=lambda n:dict(e=C(n)),mk=dict(model="Fine-Gray"))
    go("ParametricCompetingRisksRegression AFT",sp.ParametricCompetingRisksRegression.fit,z=1,extra=lambda n:dict(e=C(n)),mk=dict(model=sp.WeibullAFT))
if P=="mix":
    for d in("Weibull","Exponential","LogNormal","Gumbel"):
        for em in("plain",): go(f"MixtureModel({d})",sp.MixtureModel.fit,mk=dict(dist=getattr(sp,d),m=2),tol=2e-2,n=60)
    go("fit_best",lambda **k:sp.fit_best(**k,include=["Weibull","LogNormal","Gamma"]))
    go("ServiceAgeing",sp.WeibullServiceAgeing.fit,extra=lambda n:dict(services=[[3.0] if i%2 else [] for i in range(n)]))
    go("WeibullEquivalence",sp.WeibullEquivalence.fit,extra=lambda n:dict(x2=np.linspace(3,50,n)))
    import surpyval.univariate.parametric.parametric_fitter
    go("CustomDistribution",sp.CustomDistribution("my",lambda x,*p:(x/p[0])**p[1],["a","b"],((0,None),(0,None)),(0,np.inf)).fit)
    go("Discretize(Weibull)",sp.Discretize(sp.Weibull).fit,disc=True); go("Discretize(LogNormal)",sp.Discretize(sp.LogNormal).fit,disc=True)
    go("PromotionTime(Weibull)",sp.PromotionTime(sp.Weibull).fit)
    for nm in("Weibull",): go("Weibull offset lfp",sp.Weibull.fit,mk=dict(offset=True,lfp=True))
