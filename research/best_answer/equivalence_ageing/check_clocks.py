"""Ceilings against the log-likelihood itself at random parameters and against separate climbs."""
import sys, warnings, numpy as np
from scipy.optimize import minimize
from scipy import stats
from surpyval.univariate import _equivalence_proof as ep, _profile_proof as pp
warnings.simplefilter("ignore"); np.seterr(all="ignore")
seed=int(sys.argv[1]); N=int(sys.argv[2]); rng=np.random.default_rng(seed)
from scipy import special as sc
def logp(name,T,kind,T2,a,s,al):
    # own likelihood on the combined ages; density of the log age
    def lsf(t):
        z=a+s*np.log(t)
        if name=="Weibull": return -np.exp(z)
        if name=="LogNormal": return sc.log_ndtr(-z)
        if name=="LogLogistic": return -np.logaddexp(0,z)
        if name=="Exponential": return -np.exp(a)*t
        return np.log(sc.gammaincc(al,np.exp(a)*t))
    def lcdf(t):
        z=a+s*np.log(t)
        if name=="LogNormal": return sc.log_ndtr(z)
        if name=="LogLogistic": return -np.logaddexp(0,-z)
        return np.log(-np.expm1(lsf(t)))
    z=a+s*np.log(T)
    lpdf={"Weibull":lambda:np.log(s)+z-np.exp(z),"LogNormal":lambda:np.log(s)-z*z/2-.5*np.log(2*np.pi),
      "LogLogistic":lambda:np.log(s)+z-2*np.logaddexp(0,z),"Exponential":lambda:a+np.log(T)-np.exp(a)*T,
      "Gamma":lambda:al*(a+np.log(T))-np.exp(a)*T-sc.gammaln(al)}[name]()
    with np.errstate(all="ignore"):
        lo=np.where(T2>0,lsf(np.where(T2>0,T2,1.)),0.)
        return np.where(kind==0,lpdf,np.where(kind==1,np.where(T>0,lsf(np.where(T>0,T,1.)),0.),np.where(kind==-1,lcdf(T),lo+np.log(-np.expm1(lsf(T)-lo)))))
bad=0; stat={}
for it in range(N):
    name=["Weibull","LogNormal","LogLogistic","Exponential","Gamma"][it%5]
    n=int(rng.integers(3,9)); h=np.round(rng.exponential(3,n)+.05,2); s=np.round(rng.exponential(3,n)*rng.choice([.1,1,5],n)+.05,2)
    z=rng.random(n)
    if rng.random()<.3: s[z<.2]=0
    if rng.random()<.3: h[(z>.8)]=0
    kind=np.zeros(n) if name=="Gamma" or rng.random()<.3 else rng.choice([0,1,-1,2],n,p=[.5,.25,.1,.15])
    if (kind==0).sum()<1: continue
    f=rng.random(n); hl=np.where(kind==2,h*f,h); sl=np.where(kind==2,s*f*rng.random(n),s)
    kinds={k:np.flatnonzero(kind==v) for k,v in (("exact",0),("right",1),("left",-1),("interval",2))}
    cnt=rng.integers(1,4,n).astype(float)
    rows,row,low=pp.rows_of(name,kinds,cnt)
    H=np.where(low,hl[row],h[row]); S=np.where(low,sl[row],s[row])
    if H.max()==0 or S.max()==0: continue
    ko=H.max()/S.max(); path=ep.TwoClocks(rows,H/H.max(),S/S.max(),1.0)
    def L(k,a,sh,al=1.): 
        return float(np.sum(cnt*logp(name,h+k*s,kind,hl+k*sl,a,sh,al)))
    # separate search
    def f(v):
        k=np.exp(v[0]); val=L(k,v[1],1. if name in("Exponential",) else np.exp(v[2]),np.exp(v[2])); return -val if np.isfinite(val) else 1e10
    best=None
    for lk in np.linspace(-6,6,7):
        T=h+np.exp(lk)*ko*s; ly=np.log(np.where(T>0,T,1)); sh=1/max(ly.std(),.05)
        for q in (1.,):
            v0=[lk+np.log(ko),-sh*ly.mean() if name not in("Exponential","Gamma") else -ly.mean(),np.log(sh)]
            r=minimize(f,v0,method="Nelder-Mead",options=dict(maxiter=400,xatol=1e-7,fatol=1e-10))
            if best is None or r.fun<best.fun: best=r
    val=-best.fun
    if val>40: stat["unbounded?"]=stat.get("unbounded?",0)+1; 
    path.best=float(np.clip(np.exp(best.x[0])/ko,1e-8,1e8))
    y,gone,_=path.ages(np.array([path.best])); nd=pp.fit_nodes(rows,y,None,gone)
    cv=pp.cover(path,path.grid(nd.theta[0],nd.s[0]),val,(nd.theta[0],nd.s[0]))
    if np.isfinite(cv.top):
        key="proven"
        if cv.top<val-1e-9*max(1,abs(val)): bad+=1; print("BAD top<search",it,name,cv.top-val)
        # random points: none above the ceiling
        for _ in range(60):
            v=best.x+rng.normal(size=3)*rng.choice([.01,.3,3])
            if -f(v)>cv.top+1e-9*max(1,abs(val)): bad+=1; print("BAD point",it,name,-f(v)-cv.top)
    elif cv.best[1]>val+1e-6: key="node better"
    else: key="open"; print("open",it,name,"val",round(val,3),"k",round(path.best,8),"end",path.at_low,path.at_high,cv.best[0],cv.best[1]-val,cv.fits)
    stat[(name,key)]=stat.get((name,key),0)+1
print(bad,stat)
