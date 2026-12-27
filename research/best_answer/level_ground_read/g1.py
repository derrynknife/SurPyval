# Small samples in windows, fixed seeds; the fits of two heads, and each answer's log-likelihood by hand.
import warnings,sys,pickle,time
warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
lo,hi,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; T=float(sys.argv[4])
def sample(s):
    g=np.random.default_rng(90000+s); n=int(g.integers(4,9)); p=int(g.integers(1,3))
    Z=g.integers(0,3,(n,p)).astype(float) if s%2 else np.round(g.normal(size=(n,p)),1)
    x=np.round(g.uniform(1,10,n),1); tr=np.where(g.random(n)<.7,np.ceil(x+g.integers(0,3,n)*(g.random(n)<.5)),np.inf); tr=np.maximum(tr,x)
    tl=np.where(g.random(n)<.25,np.maximum(0,np.round(x-g.uniform(.3,3,n),1)),0.); tl=np.where(tl>=x,0,tl)
    c=np.where((g.random(n)<.2),-1,0); c=np.where((c==0)&np.isinf(tr)&(g.random(n)<.4),1,c); w=g.integers(1,4,n)
    return x,c,w,tl,tr,Z
K=[(k,d) for k in("PH","AFT","PO") for d in("Weibull","LogLogistic","Exponential","LogNormal","Gumbel")]
K=[("PH","Weibull"),("AFT","Weibull"),("AFT","LogLogistic"),("PO","LogLogistic"),("PH","Exponential"),("PO","LogLogistic"),("PH","Weibull"),("AFT","LogNormal"),("PH","Gumbel"),("AFT","Logistic")]
def sf(kind,d,params,x,Z):
    # log survival at x, by hand
    x=np.asarray(x,float)
    if d=="Exponential": a,b,cf=1/params[0],1.,params[1:]
    else: a,b,cf=params[0],params[1],params[2:]
    e=Z@cf
    with np.errstate(all="ignore"):
        if d in("Weibull","Exponential"): u=b*(np.log(x)-np.log(a))+(e if kind=="PH" else b*e); return "ev",u,b/x
        if d=="LogLogistic": u=b*(np.log(x)-np.log(a))+(-e if kind=="PO" else b*e); return "lg",u,b/x
    return None
import mpmath as mp; mp.mp.dps=40
def byhand(kind,d,params,data):
    x,c,w,tl,tr,Z=data; tot=mp.mpf(0)
    r=sf(kind,d,params,x,Z)
    if r is None: return None
    law=r[0]
    def S(u):  # survival at u, F at u
        u=mp.mpf(float(u)) if np.isfinite(u) else (mp.mpf("inf") if u>0 else mp.mpf("-inf"))
        if u==mp.inf: return mp.mpf(0),mp.mpf(1)
        if u==-mp.inf: return mp.mpf(1),mp.mpf(0)
        if law=="ev": return mp.exp(-mp.exp(u)),-mp.expm1(-mp.exp(u))
        return 1/(1+mp.exp(u)),1/(1+mp.exp(-u))
    def between(u,v): # P(u<U<=v)
        if u<0: return S(v)[1]-S(u)[1]
        return S(u)[0]-S(v)[0]
    ux=r[1]; ul=sf(kind,d,params,np.where(tl>0,tl,1e-300),Z)[1]; ul=np.where(tl>0,ul,-np.inf); ur=np.where(np.isfinite(tr),sf(kind,d,params,np.where(np.isfinite(tr),tr,1.),Z)[1],np.inf)
    for i in range(len(x)):
        den=between(ul[i],ur[i])
        if c[i]==0:
            u=mp.mpf(float(ux[i])); dens=mp.exp(u-mp.exp(u)) if law=="ev" else mp.exp(-abs(u))/(1+mp.exp(-abs(u)))**2; num=dens*mp.mpf(float(r[2][i]))
        elif c[i]==-1: num=between(ul[i],ux[i])
        else: num=between(ux[i],ur[i])
        if num<=0 or den<=0: return float("nan")
        tot+=int(w[i])*(mp.log(num)-mp.log(den))
    return float(tot)
import signal
def boom(*a): raise TimeoutError('over 25 s')
signal.signal(signal.SIGALRM,boom)
R=[];t0=time.time()
for s in range(lo,hi):
    if time.time()-t0>T: break
    k,d=K[s%len(K)]; data=x,c,w,tl,tr,Z=sample(s); t=time.time()
    signal.alarm(25)
    try:
        m=getattr(sp,k)(getattr(sp,d)).fit(x,Z=Z,c=c,n=w,tl=tl,tr=tr); P=np.asarray(m.params,float)
        R.append((s,k,d,-m.neg_ll(),byhand(k,d,P,data) if np.isfinite(P).all() else None,str(m.maximum),P,time.time()-t))
    except Exception as e: R.append((s,k,d,None,None,type(e).__name__+str(e)[:60],None,time.time()-t))
    signal.alarm(0)
    if s%20==0: pickle.dump(R,open(out,"wb"))
pickle.dump(R,open(out,"wb")); print("done",len(R),time.time()-t0)
