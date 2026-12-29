"""Regressions, bounds, posteriors and other models on a law that is a family measured otherwise, against the family's own (halved hazard: alpha is scaled)."""
import warnings, numpy as np, surpyval as sp; warnings.simplefilter("ignore")
rng=np.random.default_rng(3); x=np.sort(rng.weibull(1.7,40)*10); c=(rng.random(40)<.3)*1; Z=np.c_[rng.normal(size=40)]
class M(type(sp.Weibull)):
    def Hf(self,x,*p): return super().Hf(x,*p)/2
    def hf(self,x,*p): return super().hf(x,*p)/2
h=M("Mine"); W=sp.Weibull; t=np.array([3.,8,14])
def off(a,b): 
    a,b=np.asarray(a,float),np.asarray(b,float); return float(np.nanmax(np.abs(a-b)/np.maximum(np.abs(b),1e-9))) if a.shape==b.shape and (np.isnan(a)==np.isnan(b)).all() else "SHAPE/NAN"
for lab,f in {
 "fit sf":lambda d:d.fit(x,c=c).sf(t),"mpp":lambda d:d.fit(x,c=c,how="MPP").sf(t),"mse":lambda d:d.fit(x,c=c,how="MSE").sf(t),"mps":lambda d:d.fit(x,how="MPS").sf(t),"mom":lambda d:d.fit(x,how="MOM").sf(t),
 "wald sf":lambda d:d.fit(x,c=c).cb(t),"lr sf":lambda d:d.fit(x,c=c).cb(t,method="lr"),"lr qf":lambda d:d.fit(x,c=c).cb([.1,.5],on="qf",method="lr"),
 "lfp":lambda d:d.fit(x,c=c,lfp=True).sf(t),"zi":lambda d:d.fit(np.r_[0,0,x],zi=True).sf(t),"tl":lambda d:d.fit(x,tl=.1*x).sf(t),"offset":lambda d:d.fit(x+20,offset=True).sf(t+20),
 "PH":lambda d:sp.PH(d).fit(x,Z,c=c).sf(t,np.array([[.5]])),"PH lr":lambda d:sp.PH(d).fit(x,Z,c=c).cb(t,np.array([[.5]]),method="lr"),"AFT":lambda d:sp.AFT(d).fit(x,Z,c=c).sf(t,np.array([[.5]])),"AFT qf":lambda d:sp.AFT(d).fit(x,Z,c=c).qf(np.array([.1,.5,.9]),np.array([[.5]])),
 "PO":lambda d:sp.PO(d).fit(x,Z,c=c).sf(t,np.array([[.5]])),"AH":lambda d:sp.AH(d).fit(x,np.abs(Z),c=c).sf(t,np.array([[.5]])),
 "mean":lambda d:[d.fit(x,c=c).mean()],"mrl":lambda d:[d.fit(x,c=c).mrl(5.)] if hasattr(sp.Parametric,"mrl") else [0],"aic":lambda d:[d.fit(x,c=c).aic()],
 "discretize":lambda d:sp.Discretize(d).fit(np.ceil(x)).sf(np.ceil(t)),"competing":lambda d:sp.CompetingRisks.fit(x,np.where(c==1,None,"a"),c=c,dist=d).sf(t) if hasattr(sp,"CompetingRisks") else [0],
}.items():
    try: a=f(W)
    except Exception as e: print(lab,"family:",type(e).__name__,str(e)[:100]); continue
    try: b=f(h); print(f"{lab:12s}",off(b,a))
    except Exception as e: print(lab,"OWN:",type(e).__name__,str(e)[:200])
