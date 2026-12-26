"""Gompertz as a baseline in six units of age: does each fit reach the best that any unit reaches? Models x units."""
import numpy as np,warnings,surpyval as sp,sys,collections,time,json; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
part=int(sys.argv[1]); out=open(sys.argv[2],"w"); U=(1.,1e-3,.05,300.,1e4,1e6); Gz=sp.Gompertz
FF=lambda l:FrailtyFitter.create(Gz,l)
def mods(x,c,Z,g,tl,e,xi):
    t=lambda v,k:v*k
    M={"fr gamma":lambda k:FF("gamma").fit(x*k,c=c,groups=g),"fr logn Z":lambda k:FF("lognormal").fit(x*k,Z=Z,c=c,groups=g),"fr IG":lambda k:FF("inverse_gaussian").fit(x*k,c=c,groups=g),"fr PS":lambda k:FF("positive_stable").fit(x*k,c=c,groups=g),
    "fr units late":lambda k:FF("gamma").fit(x*k,c=c,groups=g,tl=tl*k,entry_selects="units"),"fr interval":lambda k:FF("gamma").fit(xi*k,groups=g),"fr pen":lambda k:FF("gamma").fit(x*k,Z=Z,c=c,groups=g,penalizer=.1),"CR frailty":lambda k:sp.CompetingRisksFrailty.fit(x*k,None,e,groups=g,distribution=Gz),
    "PH":lambda k:sp.PH(Gz).fit(x*k,Z=Z,c=c),"PH late":lambda k:sp.PH(Gz).fit(x*k,Z=Z,c=c,tl=tl*k),"AFT":lambda k:sp.AFT(Gz).fit(x*k,Z=Z,c=c),"PO":lambda k:sp.PO(Gz).fit(x*k,Z=Z,c=c),"AH":lambda k:sp.AH(Gz).fit(x*k,Z=Z,c=c),"CRReg":lambda k:sp.ParametricCompetingRisksRegression.fit(x*k,Z,e,dist=Gz),"PH pen":lambda k:sp.PH(Gz).fit(x*k,Z=Z,c=c,penalizer=.1),"PH fixed":lambda k:sp.PH(Gz).fit(x*k,Z=Z,c=c,fixed={"rate":.02/k}),"Promotion":lambda k:sp.PromotionTime(Gz).fit(x*k,c=c),"Mixture cure":lambda k:sp.MixtureCure(Gz).fit(x*k,Z=Z,c=c),"mixture":lambda k:sp.MixtureModel.fit(x*k,c=c,dist=Gz,m=2),"plain offset lfp":lambda k:Gz.fit(x*k,c=c,lfp=True)}
    return M
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(16):
    if s%4!=part: continue
    r=np.random.default_rng([9090,s]); G=20; g=np.repeat(np.arange(G),3); th=.5 if s%2 else .1; u=r.gamma(1/th,th,G)[g]; Z=r.normal(size=(60,1)); a=[.1,.04,-.02,.1][s%4]; E=r.exponential(1,60)/(u*.03*np.exp(.5*Z[:,0])); arg=1+a*E; y=np.where(arg>0,np.log(np.maximum(arg,1e-300))/a,1e9); cens=60.; c=(y>cens).astype(int); x=np.minimum(y,cens); tl=x*.3*(r.random(60)<.5); e=np.where(np.arange(60)%2,"a","b"); xi=np.c_[np.floor(x),np.floor(x)+1]; xi=np.where(c[:,None]==1,60.,xi); xi[c==1,1]=np.inf
    for n,f in mods(x,c,Z,g,tl,e,xi).items():
        for k in U:
            t=time.time()
            try: m=f(k); D=int((c==0).sum()) if n not in("CR frailty","CRReg") else 60; D=0 if n=="fr interval" else D; out.write(json.dumps([s,n,k,ll(m)+D*np.log(k),str(m.maximum) if hasattr(m,"maximum") else "",time.time()-t])+"\n")
            except Exception as ex: out.write(json.dumps([s,n,k,None,"REF "+str(ex)[:60],0])+"\n")
            out.flush()
