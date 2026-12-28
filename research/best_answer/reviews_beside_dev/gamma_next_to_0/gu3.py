"""Gamma fits over hundreds of powers of ten: gu3.py OUT N. What the fit says of itself against 50 digits, and whether a point nearby or far is better."""
import sys,json,time,warnings,numpy as np,mpmath as mp,surpyval as sp; mp.mp.dps=40
from scipy.optimize import minimize
def lf(a,b,x):
    if x==0: return mp.mpf(0)
    if np.isinf(x): return mp.mpf(1)
    y=b*mp.mpf(x)
    if y>400: return mp.mpf(1)
    if y>1: return 1-mp.gammainc(a,y,mp.inf,regularized=True)
    t=mp.mpf(1); u=mp.mpf(1)/a; k=0; tot=u
    while abs(u)>mp.mpf(10)**-45*abs(tot): k+=1; t*=-y/k; u=t/(a+k); tot+=u
    return tot*a*mp.exp(a*mp.log(y)-mp.loggamma(1+a))
def LL(a,lb,X,c,n,tl,tr):
    a=mp.mpf(a); b=mp.exp(mp.mpf(lb)); s=mp.mpf(0)
    for (l,h),q,m,t,u in zip(X,c,n,tl,tr):
        if q==0: v=a*mp.log(b)-mp.loggamma(a)+(a-1)*mp.log(mp.mpf(l))-b*mp.mpf(l)
        else:
            lo,hi={1:(l,u),-1:(0,h),2:(l,h)}[q]; v=lf(a,b,hi)-lf(a,b,lo); v=mp.log(v) if v>0 else mp.mpf(-10)**9
        w=lf(a,b,u)-lf(a,b,t); s+=m*(v-(mp.log(w) if w>0 else mp.mpf(-10)**9))
    return s
def case(i):
    r=np.random.default_rng([281228,22,i]); m=int(r.choice([3,4,6,10])); k=10**r.uniform(-3,-1.5); top=0 if i%4==0 else r.uniform(0,150)
    e=np.sort(-r.exponential(1/k/np.log(10)*1.0,m)); e=np.clip(e+top,-300,300); x=10.**e; c=np.zeros(m,int); u=r.uniform(size=m); kind=str(r.choice(["right","left","range","mix"])); 
    if kind in("right","mix"): c[u<.4]=1
    if kind in("left","mix"): c[u>.75]=-1
    if kind=="range": c[u<.3]=2; 
    if not (c==0).any(): c[-1]=0
    X=np.c_[x,x]; X[c==2,1]*=10**r.uniform(1,30); tl=np.zeros(m); tr=np.full(m,np.inf); w=r.uniform()
    if w<.15: tl=x*10.**-r.uniform(0,8,m); tl[c==-1]=0
    elif w<.3: tr=X[:,1]*10.**r.uniform(.3,40,m)
    n=np.ones(m,int) if r.uniform()<.6 else r.integers(1,5,m); return X,c,n,tl,tr,dict(i=i,m=m,k=k,kind=kind,win="tl" if w<.15 else "tr" if w<.3 else "",low=float(x.min()))
if __name__=="__main__":
    out=open(sys.argv[1],"w")
    for i in range(int(sys.argv[2])):
        X,c,n,tl,tr,R=case(i); kw={}
        if R["win"]: kw={R["win"]:{"tl":tl,"tr":tr}[R["win"]]}
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: f=sp.Gamma.fit(X if (c==2).any() else X[:,0],c=c,n=n,**kw); R.update(p=f.params.tolist(),ll=float(f.log_likelihood),mx=f.maximum,op=str(f.optimizer),gap=f.maximum_gap)
            except Exception as e: R.update(err=type(e).__name__,msg=str(e)[:130])
        R["t"]=time.time()-t
        if "p" in R and R["p"][0]>0 and R["p"][1]>0:
            a,lb=R["p"][0],np.log(R["p"][1]); R["true"]=float(LL(a,lb,X,c,n,tl,tr))
            if i%3==0 or str(R["mx"]).startswith("ver"):
                g=lambda q:-float(LL(np.exp(q[0]),q[1]/np.exp(q[0]),X,c,n,tl,tr)); best=max(-minimize(g,[np.log(a)+d,lb*a],method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-9,maxiter=150)).fun for d in(0.,.5)); R["better"]=best-R["true"]
        out.write(json.dumps(R,default=float)+"\n"); out.flush()
