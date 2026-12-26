"""The changed law as part of other models; also under the family's own name."""
from shift import *
from surpyval.multivariate import Clayton
RX=np.concatenate([np.cumsum(np.round(np.random.default_rng(k).weibull(1.5,6)*6+.5,2)) for k in range(6)]); RI=np.repeat(np.arange(6),6); RC=np.tile([0,0,0,0,0,1],6); RZ=np.where(RI%2,1.,-1.)[:,None]; gp=np.arange(24)%8
def ll(m):
    for n in ("neg_ll","_neg_ll"):
        v=getattr(m,n,None)
        if v is not None: return -float(v() if callable(v) else v)
    v=getattr(m,"log_likelihood",None); return float(v() if callable(v) else v)
U={"PH":lambda D:sp.PH(D).fit(X,Z=Z,c=C),"AFT":lambda D:sp.AFT(D).fit(X,Z=Z,c=C),"PO":lambda D:sp.PO(D).fit(X,Z=Z,c=C),"AH":lambda D:sp.AH(D).fit(X,Z=Z,c=C),"Distributional":lambda D:sp.Distributional(D).fit(X,Z=Z,c=C),"Frailty":lambda D:sp.Frailty(D).fit(X,Z=Z,c=C,groups=gp),"PCR":lambda D:sp.ParametricCompetingRisks.fit(X,E,c=C,dist=D),
 "GRP":lambda D:sp.GeneralizedRenewal.fit(RX,i=RI,c=RC,dist=D),"G1":lambda D:sp.GeneralizedOneRenewal.fit(RX,i=RI,c=RC,dist=D),"ARA":lambda D:sp.ARA.fit(RX,i=RI,c=RC,dist=D),"PIR":lambda D:sp.ProportionalIntensityRenewal.fit(RX,RZ,i=RI,c=RC,dist=D),"PIG1":lambda D:sp.ProportionalIntensityG1Renewal.fit(RX,RZ,i=RI,c=RC,dist=D),"Mixture":lambda D:sp.MixtureModel.fit(X,c=C,dist=D,m=2),"Clayton":lambda D:Clayton.fit(np.c_[X,X[::-1]],margins=[D,D]),"PromotionTime":lambda D:sp.PromotionTime(D).fit(X,c=C),"Discretize":lambda D:sp.Discretize(D).fit(np.ceil(X),c=C),"PCRsk":lambda D:sp.ParametricMultiState.fit(X,np.where(C==1,None,"dead").astype(object),np.full(24,"well",object),dist=D),"Equivalence":lambda D:sp.Equivalence(D).fit(X,x2=X*1.3+1,c=C),"fit_best":None}
for name in ("Exponential","Normal","LogNormal","Weibull"):
    g,inv=F[name]; fam=getattr(sp,name)
    for lab,D in (("own name",shifted(name,g)),("family's name",shifted(name,g,cname=type(fam).__name__,iname=name))):
        for u,f in U.items():
            if f is None: continue
            try: a=f(fam)
            except Exception as e: continue
            try: b=f(D)
            except Exception as e: print(name,lab,u,"mine refuses:",type(e).__name__,str(e)[:110]); continue
            try: d=ll(a)-ll(b)
            except Exception as e: d="no ll "+str(e)[:40]
            mx=getattr(b,"maximum",None); ck=""
            if isinstance(d,str) or abs(d)>2e-4 or mx=="verified": print(name,lab,u,"ll family less mine",d,mx,getattr(a,"maximum",None))
