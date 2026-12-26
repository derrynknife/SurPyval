"""Regressions and frailties with a Gompertz where all ages are far from 0, beside dev."""
import numpy as np,warnings,surpyval as sp,sys,json,time; warnings.simplefilter("ignore"); Gz=sp.Gompertz
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
part=int(sys.argv[1]); out=open(sys.argv[2],"w"); FF=lambda l:FrailtyFitter.create(Gz,l)
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(48):
    if s%2!=part: continue
    r=np.random.default_rng([9150,s]); G=[8,25][s%2]; n=G*3; g=np.repeat(np.arange(G),3); a=[.1,.02,-.03,1.][s%4]; u=r.gamma(2,.5,G)[g]; Z=r.normal(size=(n,1)); E=r.exponential(1,n)/(.05*u*np.exp(.4*Z[:,0])); arg=1+a*E; y=np.where(arg>0,np.log(np.maximum(arg,1e-300))/a,200.); far=[100.,300.,2000.][s%3]; x=far+np.minimum(y,200.); q=np.quantile(x,.85); c=(x>q).astype(int); x=np.minimum(x,q); e=np.where(r.random(n)<.5,"a","b").astype(object)
    F={"PH":lambda:sp.PH(Gz).fit(x,Z=Z,c=c),"PH late":lambda:sp.PH(Gz).fit(x,Z=Z,c=c,tl=far+(x-far)*.3),"AFT":lambda:sp.AFT(Gz).fit(x,Z=Z,c=c),"PO":lambda:sp.PO(Gz).fit(x,Z=Z,c=c),"PH window":lambda:sp.PH(Gz).fit(x[c==0],Z=Z[c==0],tr=q+1.),"PH held":lambda:sp.PH(Gz).fit(x,Z=Z,c=c,fixed={"beta_0":.4}),"CR interval":lambda:sp.ParametricCompetingRisksRegression.fit(None,xl=np.floor(x/4)*4,xr=np.floor(x/4)*4+4,Z=Z,e=e,model=sp.PH(Gz)),
       "fr gamma":lambda:FF("gamma").fit(x,c=c,groups=g),"fr logn":lambda:FF("lognormal").fit(x,Z=Z,c=c,groups=g),"fr IG":lambda:FF("inverse_gaussian").fit(x,c=c,groups=g),"fr PS":lambda:FF("positive_stable").fit(x,c=c,groups=g),"fr late":lambda:FF("gamma").fit(x,c=c,groups=g,tl=far,entry_selects="units"),"fr late gr":lambda:FF("gamma").fit(x,c=c,groups=g,tl=np.where(g%2,far+(x-far)*.2,0))}
    for nm,f in F.items():
        t=time.time()
        try: m=f(); out.write(json.dumps([s,nm,far,ll(m),str(getattr(m,"maximum","")),np.ravel(np.asarray(getattr(m,"params",0),float)).tolist(),time.time()-t])+"\n")
        except Exception as ex: out.write(json.dumps([s,nm,far,None,"REF "+str(ex)[:60],None,0])+"\n")
