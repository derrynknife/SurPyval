"""Public Turnbull fits: log-likelihood from the curve alone, to compare versions; and what each says."""
import sys,pickle,time,warnings;import numpy as np,surpyval as sp
warnings.simplefilter("ignore");r=np.random.default_rng(3);out=[]
def one(xl,xr,tl,tr,n,alg="EM"):
    t=time.time()
    try:
        m=sp.Turnbull.fit(xl=xl,xr=xr,tl=tl,tr=tr,turnbull_estimator="Kaplan-Meier",**({} if alg=="EM" else {"algorithm":alg}))
    except Exception as e: return (type(e).__name__+str(e)[:60],None,0,None)
    dt=time.time()-t;eps=1e-7
    F=lambda v:np.where(np.isneginf(v),0.,np.where(np.isposinf(v),1.,1-np.asarray(m.sf(np.clip(v,-1e300,1e300)),float)))
    a=F(np.where(xl==xr,xl-eps,xl));b=F(xr);A=F(tl) if tl is not None else 0.;B=F(tr) if tr is not None else 1.
    with np.errstate(all="ignore"): ll=np.sum(np.log(b-a)-np.log(B-A))
    return getattr(m,"maximum",None),getattr(m,"maximum_gap",None),dt,float(ll)
for k in range(60):
    N=int([30,200,2000][k%3]) ;T=np.round(r.weibull(1.5,N)*10+.1,1);kind=["none","left","exactleft","both"][(k//3)%4]
    w=np.round(r.uniform(.5,6,N));xl=np.maximum(np.floor(T/w)*w,0.);xr=xl+w;ex=r.random(N)<(.3 if kind!="exactleft" else 1);xl=np.where(ex,T,xl);xr=np.where(ex,T,xr);rc=(r.random(N)<.2)&(kind!="both");xr=np.where(rc,np.inf,xr);xl=np.where(rc,T,xl)
    tl=np.minimum(np.round(r.uniform(0,6,N)),np.floor(xl)-1) if kind!="none" else None
    if tl is not None: tl=np.where(tl<=0,-np.inf if kind=="both" else 0,tl)
    if kind=="exactleft" or kind=="left": tl=np.maximum(tl,0);keep=(xl>tl)|((xl==0)&(tl==0));xl,xr,tl=xl[keep],xr[keep],tl[keep]
    tr=np.where(np.isfinite(xr),np.ceil(xr)+np.round(r.uniform(1,9,len(xr))),np.inf) if kind=="both" else None
    out.append((k,kind,N)+one(xl,xr,tl,tr,N,"EM"))
pickle.dump(out,open(sys.argv[1],"wb"))
