import numpy as np,warnings,surpyval as sp,json; warnings.simplefilter("ignore"); Gz=sp.Gompertz
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(5):
    r=np.random.default_rng([9091,s]); g=np.repeat(np.arange(20),4); u=r.gamma(2,.5,20)[g]; Z=r.normal(size=(80,1)); x=np.log1p(.1*r.exponential(1,80)/(u*.03))/.1; c=x>40; x=np.minimum(x,40); e=np.where(c,None,np.where(r.random(80)<.5,"a","b")).astype(object); xi=np.c_[np.floor(x),np.floor(x)+1]
    M={"CR frailty":lambda k:sp.CompetingRisksFrailty.fit(x*k,None,e,groups=g,distribution=Gz),"CR frailty Z":lambda k:sp.CompetingRisksFrailty.fit(x*k,Z,e,groups=g,distribution=Gz),"CRReg":lambda k:sp.ParametricCompetingRisksRegression.fit(x*k,Z,e,distribution=Gz),"PCR":lambda k:sp.ParametricCompetingRisks.fit(x*k,e=e,dist=Gz),"PromotionReg":lambda k:sp.PromotionTimeCure(Gz).fit(x*k,Z=Z,c=c.astype(int)),"MixtureCure":lambda k:sp.MixtureCure(Gz).fit(x*k,Z=Z,c=c.astype(int)),"renewal":lambda k:sp.GeneralizedRenewal.fit(np.cumsum(x[:20])*k,dist=Gz)}
    for n,f in M.items():
        o=[]
        for k in (1.,1e-3,300.,1e4,1e6):
            try: m=f(k); D=(~c).sum() if n!="renewal" else 20; o.append("%.5f %s"%(ll(m)+D*np.log(k),str(getattr(m,"maximum",""))[:5]))
            except Exception as ex: o.append("REF "+str(ex)[:50])
        print(s,n,"|".join(o),flush=True)
# others bit for bit: a life model, a parameterised AFT, PH Weibull at large ages
r=np.random.default_rng(9092); V=np.repeat([1.,2.,3.],15); x=100*V**-1.5*r.weibull(2,45)*50; from surpyval.life_models import Power
for d in (sp.Weibull,sp.LogNormal,sp.Exponential): m=sp.AcceleratedLife(d,Power).fit(x,Z=V); print("BITS",d.name,np.asarray(m.params).tolist(),m.maximum)
for d in (sp.Weibull,sp.Gamma,sp.Gumbel,sp.Normal): 
    for K in (sp.PH,sp.AFT,sp.PO):
        try: m=K(d).fit(x,Z=V[:,None]); print("BITS",K.__name__ if hasattr(K,"__name__") else K,d.name,np.asarray(m.params).tolist(),m.maximum)
        except Exception as ex: print("BITS",d.name,str(ex)[:60])
