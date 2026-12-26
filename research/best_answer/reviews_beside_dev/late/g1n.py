"""One-sample, additive and penalised Gompertz fits: many kinds and shapes of data, in several units, beside dev."""
import numpy as np,warnings,surpyval as sp,sys,json,time; warnings.simplefilter("ignore"); Gz=sp.Gompertz
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
part=int(sys.argv[1]); out=open(sys.argv[2],"w")
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(40):
    if s%4!=part: continue
    r=np.random.default_rng([9160,s]); n=int([12,40,150][s%3]); a=[.1,.02,-.03,1.][r.integers(4)]; E=r.exponential(1,n)/.05; arg=1+a*E; y=np.where(arg>0,np.log(np.maximum(arg,1e-300))/a,200.); far=[0,0,300.][r.integers(3)] if s%2 else float(r.choice([20.,60.,150.])); x=far+np.minimum(y,200.); q=np.quantile(x,.85); c=(x>q).astype(int); x=np.minimum(x,q); Z=r.normal(size=(n,2)); g=np.arange(n)%max(3,n//5); ev=c==0
    for k in (1.,1e-3,30.,1e4):
        X=x*k; D=ev.sum()
        F={"plain":lambda:Gz.fit(X,c=c),"offset":lambda:Gz.fit(X,c=c,offset=True),"lfp":lambda:Gz.fit(X,c=c,lfp=True),"late":lambda:Gz.fit(X,c=c,tl=(far+(x-far)*.3)*k),"window":lambda:Gz.fit(X[ev],tr=q*k),"rate held":lambda:Gz.fit(X,c=c,fixed={"rate":.03/k}),"shape held":lambda:Gz.fit(X,c=c,fixed={"shape":.05/k}),"zi":lambda:Gz.fit(np.r_[X,0,0],c=np.r_[c,0,0],zi=True),"interval":lambda:Gz.fit(xl=np.maximum(np.floor(x)-.5,0)*k,xr=(np.floor(x)+1.5)*k),
           "AH":lambda:sp.AH(Gz).fit(X,Z=Z,c=c),"AH late":lambda:sp.AH(Gz).fit(X,Z=Z,c=c,tl=x*.3*k),"pen fr":lambda:FrailtyFitter.create(Gz,"gamma").fit(X,Z=Z,c=c,groups=g,penalizer=.1),"pen fr logn lasso":lambda:FrailtyFitter.create(Gz,"lognormal").fit(X,Z=Z,c=c,groups=g,penalizer=.1,l1_ratio=1.),"MSE":lambda:Gz.fit(X,c=c,how="MSE"),"MPS":lambda:Gz.fit(X,c=c,how="MPS")}
        for nm,f in F.items():
            t=time.time()
            try:
                m=f(); p=np.asarray(m.params,float); dd=0 if nm=="interval" else D
                out.write(json.dumps([s,nm,k,ll(m)+dd*np.log(k),m.maximum,(p*(1 if "pen" in nm or nm.startswith("AH") else k)).tolist(),far,time.time()-t])+"\n")
            except Exception as e: out.write(json.dumps([s,nm,k,None,"REF "+str(e)[:50],None,far,0])+"\n")
