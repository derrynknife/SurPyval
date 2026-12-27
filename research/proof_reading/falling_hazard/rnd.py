"""Random regressions with windows of truncation and of failure: label, estimates, log-likelihood, time (seeds 0..)."""
import sys,json,time,numpy as np,surpyval as sp,warnings; out=[]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([2401,s]); law=["Gompertz","Weibull","LogNormal","Gompertz","Gamma","Normal"][s%6]; kind=["PH","AFT","PO"][s//6%3]; n=int(r.integers(20,120)); Z=r.normal(size=n)
    a=float(r.choice([-1,1])*10**r.uniform(-2,-.3)); q=-np.log(r.random(4*n))*np.exp(-.3*np.repeat(Z,4)); w=1+a*q/.1; T=np.where(w>0,np.log(np.maximum(w,1e-300))/a,200.); T=np.minimum(T,200.)
    tl=np.where(r.random(4*n)<.5,r.uniform(0,40,4*n),0); tr=np.where(r.random(4*n)<.4,tl+r.uniform(2,40,4*n),np.inf); ok=(T>tl)&(T<tr); T,tl,tr,z=T[ok][:n],tl[ok][:n],tr[ok][:n],np.repeat(Z,4)[ok][:n]
    if len(T)<8: continue
    cen=(~np.isfinite(tr))&((r.random(len(T))<.3)|(T>=200)); inter=(~cen)&(r.random(len(T))<.4); X=np.c_[T,T]; X[inter,0]=np.maximum(np.floor(T[inter]),tl[inter]); X[inter,1]=np.minimum(np.floor(T[inter])+1,tr[inter]); c=np.where(cen,1,np.where(inter,2,0)); t0=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=getattr(sp,kind)(getattr(sp,law)).fit(X,z[:,None],c=c,tl=tl,tr=tr); v=[m.maximum,m.params.tolist(),float(m.neg_ll())]
        except Exception as e: v=["raised",type(e).__name__,str(e)[:80]]
    out.append([s,law,kind,v,sorted({str(k.message)[:40] for k in W}),time.time()-t0])
json.dump(out,open(sys.argv[3],"w"))
