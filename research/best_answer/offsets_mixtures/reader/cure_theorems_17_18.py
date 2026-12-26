# Theorems 17 and 18 against what the fit does: exact failures and running units, no covariate on the share
import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy.optimize import minimize
from scipy import stats,special
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([17,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); ex={}; worst=0
life={"LogNormal":"mu","Gamma":"beta","Weibull":"alpha","LogLogistic":"alpha","Exponential":"failure_rate"}
def nll(nm,X,y,c,n):
    k=X.shape[1]
    def f(v,p1=False):
        a=X@v[:k]; p=1. if p1 else special.expit(v[-1]); q=np.exp(v[k]) if nm!="Exponential" else 1.
        if nm=="Gamma": u=y-a; F=special.gammainc(q,np.exp(u)); S=special.gammaincc(q,np.exp(u)); lf=q*u-np.exp(u)-special.gammaln(q)
        else:
            z=q*(y-a); d={"LogNormal":stats.norm,"LogLogistic":stats.logistic}.get(nm,stats.gumbel_l); lf=np.log(q)+d.logpdf(z); S=d.sf(z); 
        r=np.where(c==0,np.log(p)+lf,np.log1p(-p+p*S) if p<1 else np.log(S)); s=-(r@n); return s if np.isfinite(s) else 1e12
    return f
while time.time()-t0<float(sys.argv[2]):
    nm=list(life)[rng.integers(5)]; kind=["none","group","number","groups3"][rng.integers(4)]; N=int(rng.choice([5,8,15,40])); 
    g=np.zeros(N) if kind=="none" else rng.integers(0,2,N).astype(float) if kind=="group" else rng.normal(size=N).round(2) if kind=="number" else rng.integers(0,3,N)
    Z=g[:,None] if kind!="groups3" else np.c_[g==1,g==2].astype(float)
    T=np.round(10*rng.weibull(rng.choice([.7,2,5]),N)*np.exp(.4*(g if kind!="none" else 0)),2)+.01; cured=rng.random(N)<rng.choice([0,0,.3]); end=float(rng.choice([4.,8.,12.,60.])); T=np.where(cured,1e9,T); x=np.minimum(T,end); c=(T>end).astype(int); n=rng.integers(1,4,N)
    if rng.random()<.12: x=np.where(c==0,x[np.argmax(c==0)] if (c==0).any() else x,x) if kind in("none","number") else x
    if not (c==0).any(): continue
    X=np.c_[np.ones(N),Z] if kind!="none" else np.ones((N,1)); y=np.log(x); E=c==0
    if np.linalg.matrix_rank(X[E])<X.shape[1]: want="not spanned"
    else:
        r=y[E]-X[E]@np.linalg.lstsq(X[E],y[E],rcond=None)[0]; want="none" if np.abs(r).max()<1e-9 and nm!="Exponential" else "exists"
    try:
        m=sp.MixtureCure(getattr(sp,nm),covariates={life[nm]:list(range(Z.shape[1]))} if kind!="none" else {}).fit(x,Z,c=c,n=n); got=m.maximum
    except Exception as e: got=type(e).__name__; m=None; msg=str(e)[:160]
    C[want,nm,got]+=1
    if want=="exists" and (m is None or got in("no finite maximum",)): ex.setdefault((nm,kind,got),[]).append((x.tolist(),g.tolist(),c.tolist(),n.tolist(),msg if m is None else m.params.tolist()))
    if want=="none" and m is not None: ex.setdefault((nm,kind,"FITTED none "+got),[]).append((x.tolist(),g.tolist(),c.tolist(),n.tolist()))
    if m is not None and want=="exists":
        f=nll(nm,X,y,c,n); best=1e12; k=X.shape[1]; q0=X.shape[1]+(nm!="Exponential")
        b=np.linalg.lstsq(X[E],y[E],rcond=None)[0]
        for l in(-1,1,4):
            v=np.r_[b,[0.5]*(nm!="Exponential"),l]; o=minimize(f,v,method="Nelder-Mead",options=dict(maxiter=1500,fatol=1e-9,xatol=1e-7)); best=min(best,o.fun)
        o=minimize(lambda v:f(np.r_[v,0],True),v[:-1],method="Nelder-Mead",options=dict(maxiter=1500,fatol=1e-9,xatol=1e-7)); best=min(best,o.fun)
        const=float(n[E]@y[E]) if True else 0; by=m._neg_ll-(best+const); 
        C["beaten",got]+=by>2e-6*(1 if got=="verified" else 500); 
        if got=="verified" and by>worst: worst=by; wx=(nm,kind,x.tolist(),g.tolist(),c.tolist(),n.tolist(),m.params.tolist(),by)
for k_,v in sorted(C.items()): print(v,*k_)
for k_,v in ex.items(): print("EX",k_,len(v),v[0])
print("worst above a verified fit",worst,wx if worst>2e-6 else "")
