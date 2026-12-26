"""Ceilings against the log-likelihood itself at random parameters and against separate climbs."""
import sys, warnings, numpy as np
from scipy.optimize import minimize
from scipy import stats
from surpyval.univariate import _service_proof as ep, _profile_proof as pp
from surpyval.univariate._service_data import ServiceData
import surpyval as sp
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
    n=int(rng.integers(3,9)); T=np.round(rng.exponential(5,n)+.3,2)
    kind=np.zeros(n) if name=="Gamma" or rng.random()<.3 else rng.choice([0,1,-1,2],n,p=[.5,.25,.1,.15])
    if (kind==0).sum()<1: continue
    sv=[]
    for t in T:
        u=rng.random(); g=rng.choice([1,2.5,4])
        sv.append([] if u<.25 else list(np.arange(g,t,g)) if u<.6 else list(np.round(np.sort(rng.random(rng.integers(1,4)))*t*.95+.01,2)))
    Tl=np.where(kind==2,np.round(T*rng.random(n),2),T); cnt=rng.integers(1,4,n).astype(float)
    try: d=ServiceData(np.column_stack([Tl,T]),sv,kind,cnt)
    except ValueError: continue
    if all(not len(q) for q in d.services): continue
    m=d.longest; path=ep.path_of(getattr(sp,name),d,0.); rows=path.rows
    def eff(t,q,b):
        e=np.concatenate([[0],[v for v in q if v<t],[t]]); g=np.diff(e)
        return (np.sum(np.expm1(b*g))/b if b else t), g[-1]
    def L(b,a,sh,al=1.):
        b=b/m
        V=np.array([eff(t,q,b) for t,q in zip(d.x,d.services)]); V2=np.array([eff(t,q,b)[0] if t>0 else 0. for t,q in zip(d.x_lo,d.services)])
        ex=d.c==0
        return float(np.sum(d.n*logp(name,V[:,0],d.c,np.where(d.c==2,V2,V[:,0]),a,sh,al)))+float(np.sum((d.n*(b*V[:,1]-np.log(V[:,0])))[ex]))
    # separate search
    def f(v):
        k=v[0]; val=L(k,v[1],1. if name in("Exponential",) else np.exp(v[2]),np.exp(v[2])); return -val if np.isfinite(val) else 1e10
    best=None
    for lk in (-12,-2,.3,6):
        ly=np.log([eff(t,q,lk/m)[0] for t,q in zip(d.x,d.services)]); sh=1/max(ly.std(),.05)
        for q in (1.,):
            v0=[lk,-sh*ly.mean() if name not in("Exponential","Gamma") else -ly.mean(),np.log(sh)]
            r=minimize(f,v0,method="Nelder-Mead",options=dict(maxiter=400,xatol=1e-7,fatol=1e-10))
            if best is None or r.fun<best.fun: best=r
    val=-best.fun
    if val>40: stat["unbounded?"]=stat.get("unbounded?",0)+1; 
    path.best=float(best.x[0])
    y,gone,_=path.ages(np.array([path.best])); nd=pp.fit_nodes(rows,y,None,gone); own=R0=float(rows.failures)*np.log(m)
    val+=R0; cv=pp.cover(path,path.grid(nd.theta[0],nd.s[0]),val,(nd.theta[0],nd.s[0]))
    if np.isfinite(cv.top):
        key="proven"
        if cv.top<val-1e-9*max(1,abs(val)): bad+=1; print("BAD top<search",it,name,cv.top-val)
        # random points: none above the ceiling
        for _ in range(60):
            v=best.x+rng.normal(size=3)*rng.choice([.01,.3,3])
            if -f(v)+R0>cv.top+1e-9*max(1,abs(val)): bad+=1; print("BAD point",it,name,-f(v)+R0-cv.top)
    elif cv.best[1]>val+1e-6: key="node better"
    else: key="open"; print("open",it,name,"val",round(val,3),"k",round(path.best,8),"sm",[round(float(x),3) for x in path.since/path.longest[:rows.exact]],cv.best[0],cv.best[1]-val,cv.fits)
    stat[(name,key)]=stat.get((name,key),0)+1
print(bad,stat)
