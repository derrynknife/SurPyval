import sys, json, warnings, signal
import numpy as np, surpyval as sp
warnings.simplefilter("ignore"); np.seterr(all="ignore")
what, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
class Slow(Exception): pass
def al(*a): raise Slow()
signal.signal(signal.SIGALRM, al)
SHAPES=("ordinary","end","last","first","two","heavy","empty","early")
def data(seed):
    """Ages, censoring, a two-level or continuous covariate and groups, of one of eight shapes."""
    r=np.random.default_rng(seed); shape=SHAPES[seed%8]; G=int(r.integers(3,6)); per=int(r.integers(2,6)); n=G*per
    g=np.repeat(np.arange(G),per); x=np.round(r.weibull(r.choice([.8,1.5,3]),n)*10+.3,2); c=(r.random(n)<.25).astype(int)
    if shape=="end":
        w=np.round(r.uniform(5,20,G),1); x=w[g].copy(); e=np.zeros(n); c=(r.random(n)<.5).astype(int); x=np.where(c==1,x,x)
    if shape=="last": w=20.; x=np.where(c==0,np.round(r.uniform(18,20,n),2),20.)
    if shape=="first": x=np.where(c==0,np.round(r.uniform(.1,2,n),2),20.)
    if shape=="two": x=r.choice([4.,9.],n)
    if shape=="heavy": c=(r.random(n)<.8).astype(int)
    if shape=="empty": c=np.where(g==0,1,c)
    if shape=="early": x[0],c[0]=.01,0
    if (c==0).sum()<2: c[:2]=0
    Z=(g%2 if seed//8%2 else (r.random(n)<.5)).astype(float)[:,None] if seed//16%2 else np.round(r.normal(size=n),2)[:,None]
    return r,shape,x,c,Z,g
def rec(name,f,seed,shape):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); signal.alarm(40)
        try:
            m=f(); q=getattr(m,"neg_ll",None); q=q() if callable(q) else q
            if q is None: q=getattr(m,"_neg_ll",np.nan)
            p=getattr(m,"params",None)
            if p is None: p=np.r_[getattr(m,"beta",[]),getattr(m,"theta",np.nan)]
            o=dict(max=str(getattr(m,"maximum",None)),nll=float(q) if np.ndim(q)==0 and not callable(q) else None,p=[float(v) for v in np.ravel(np.asarray(p,float))],ex=str(getattr(m,"maximum_exists","-")))
            if hasattr(m,"theta") and np.ndim(getattr(m,"theta"))==0: o["theta"]=float(m.theta)
        except Slow: o=dict(max="SLOW")
        except Exception as e: o=dict(max="RAISES "+type(e).__name__,msg=str(e)[:160])
        signal.alarm(0)
    o.update(name=name,seed=seed,shape=shape,warn=[str(a.message)[:140] for a in w if issubclass(a.category,UserWarning)]); print(json.dumps(o),flush=True)
D=lambda q: getattr(sp,q)
for s in range(lo,hi):
    r,sh,x,c,Z,g=data(s); go=lambda k,f: rec(k,f,s,sh)
    if what=="regressions":
        for q in ("Weibull","LogNormal","Logistic","Normal","Gumbel"): go("PH "+q,lambda:sp.PH(D(q)).fit(x,Z=Z,c=c))
        for q in ("Weibull","LogNormal"): go("PO "+q,lambda:sp.PO(D(q)).fit(x,Z=Z,c=c))
        go("AFT LogNormal",lambda:sp.AFTFitter if False else sp.AFT(sp.LogNormal).fit(x,Z=Z,c=c))
    if what=="frailty":
        for q in ("Weibull","Exponential","LogNormal","Gamma"):
            for fam in ("gamma","inverse_gaussian","lognormal"): go(f"Frailty {q} {fam}",lambda:sp.Frailty(D(q),fam).fit(x,Z=Z,c=c,groups=g))
        go("CoxFrailty gamma",lambda:sp.CoxFrailty.fit(x,Z,c=c,groups=g)); go("CoxFrailty lognormal",lambda:sp.CoxFrailty.fit(x,Z,c=c,groups=g,family="lognormal"))
        e=np.where(c==1,None,np.where(r.random(x.size)<.5,"a","b")).astype(object); go("CRFrailty",lambda:sp.CompetingRisksFrailty.fit(x,Z,e,c=c,groups=g))
    if what=="additive-distributional":
        for q in ("Weibull","LogNormal","Normal","Logistic","LogLogistic","Gumbel"): go("Distributional "+q,lambda:sp.Distributional(D(q)).fit(x,Z=Z,c=c))
        go("AH Weibull",lambda:sp.AH(sp.Weibull).fit(x,Z=Z,c=c)); st=1.+(g%3)
        for q in ("Weibull","LogNormal"): go("AL linear "+q,lambda:sp.AcceleratedLife(D(q),sp.life_models.Linear).fit(x,Z=st,c=c))
    if what=="equivalence-ageing":
        x2=np.round(x*r.uniform(.2,3,x.size)+.1,2); sv=[[float(np.round(v*u,2)) for u in np.sort(r.random(int(r.integers(0,3))))] for v in x]
        for q in ("Weibull","LogNormal","Exponential"): go("Equivalence "+q,lambda:sp.Equivalence(D(q)).fit(x,x2=x2,c=c))
        for q in ("Weibull","LogNormal","Exponential"): go("Service "+q,lambda:sp.ServiceAgeing(D(q)).fit(x,services=sv,c=c))
        go("Service Weibull power p",lambda:sp.ServiceAgeing(sp.Weibull).fit(x,services=sv,c=c,rate="power",fixed={"p":1.5}))
    if what=="multistate":
        m=int(r.integers(3,8)); i=np.repeat(np.arange(m),5); t=np.tile(np.arange(5.),m)+np.round(r.random(5*m)*.4,2)
        for k in (2,3):
            if sh in("two","end"): st=np.tile(np.arange(5)%k,m)
            elif sh in("first","last"): st=np.minimum(r.integers(0,2,5*m)*(np.tile(np.arange(5),m)>2),k-1)
            else: st=r.integers(0,k,5*m)
            go(f"Panel {k}",lambda:sp.PanelMultiState.fit(i=i,x=t,s=st,transitions=[(a,(a+1)%k) for a in range(k)]+([(1,0)] if k==3 else [])))
        e=np.where(c==1,None,np.where(r.random(x.size)<.5,"a","b")).astype(object); lo_=np.floor(x)
        for q in ("Weibull","Exponential"): go("PCR ranges "+q,lambda:sp.ParametricCompetingRisks.fit(np.c_[lo_,lo_+(c==0)],e,c=np.where(c==1,1,2),dist=D(q)))
    if what in ("larger-families","gamma-beta","truncated","other-measures"):
        fam={"larger-families":("GeneralizedGamma","ExpoWeibull","GeneralizedF","Beta4"),"gamma-beta":("Gompertz","Gamma","Beta","InverseGaussian"),"truncated":("Weibull","LogNormal","Gompertz","BirnbaumSaunders","Gamma","Logistic"),"other-measures":("Weibull","LogNormal","Gompertz","Gumbel","Gamma")}[what]
        for q in fam:
            X=x/(x.max()*1.1) if q=="Beta" else x
            if what=="truncated":
                go(q+" tl",lambda:D(q).fit(X,c=c,tl=np.round(X*r.uniform(0,.9,X.size),2))); go(q+" tr",lambda:D(q).fit(X,tr=X.max()*1.05)); go(q+" some tr",lambda:D(q).fit(X,tr=np.where(np.arange(X.size)%3==0,X*1.5,np.inf)))
            elif what=="other-measures":
                go(q+" MPS",lambda:D(q).fit(X,how="MPS")); go(q+" MSE",lambda:D(q).fit(X,c=c,how="MSE"))
                if q!="Gompertz": go(q+" MPS offset",lambda:D(q).fit(X,how="MPS",offset=True))
            else:
                go(q,lambda:D(q).fit(X,c=c)); cc=np.where(np.arange(X.size)%4==1,-1,c); go(q+" left",lambda:D(q).fit(X,c=cc))
