"""Gamma and Wiener processes, stress or none: fits, refusals, moved fits against a search written apart."""
import sys,warnings,time,pickle;import numpy as np
from collections import Counter
from scipy.special import gammaln
from scipy.optimize import minimize_scalar,minimize
from surpyval.degradation import GammaProcess,WienerProcess
KIND,seed,count=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);OUT=sys.argv[4] if len(sys.argv)>4 else None
try: from surpyval.degradation import _process_proof as pp;NEW=True
except ImportError: NEW=False
def nll_g(g,dt,dy,s):
    """best over alpha, beta of the gamma negative log-likelihood (doubles)"""
    e=s@g;tau=dt*np.exp(e-e.max());ly=np.log(dy);n=len(dy);Y=dy.sum();T=tau.sum()
    if tau.min()<=0: return np.inf
    def f(la):
        k=np.exp(la)*tau;K=k.sum();lb=np.log(K/Y)
        r=np.where(k>1e4,k-.5*np.log(k/(2*np.pi))-1/(12*np.maximum(k,1)),0)
        # terms: lgamma(k)-k log b-(k-1)log y+b y ; grouped around k log(k/(b y))
        lg=np.where(k>1e4,.5*np.log(2*np.pi/np.maximum(k,1e-300))+1/(12*np.maximum(k,1))+k*np.log1p((k-K*dy/Y)/(K*dy/Y))-k,gammaln(k)-k*np.log(K*dy/Y))
        return float(np.sum(lg+ly)+K)
    L=np.linspace(-14,45,60)-np.log(T/n);v=[f(x) for x in L];j=int(np.argmin(v))
    r=minimize_scalar(f,bounds=(L[max(j-1,0)],L[min(j+1,59)]),method="bounded",options=dict(xatol=1e-10));return min(r.fun,v[j])
def nll_w(g,dt,dy,s):
    e=s@g;e=e-e.mean();tau=dt*np.exp(e);mu=dy.sum()/tau.sum();S=np.sum((dy-mu*tau)**2/tau);n=len(dy)
    return .5*n*np.log(S/n)+.5*np.sum(np.log(2*np.pi*tau))+n/2 if S>0 else -np.inf
def make(r,q):
    U=int(r.integers(2,7));lev=[np.round(r.uniform(0,3,int(r.integers(2,4))),r.integers(1,3)) for _ in range(max(q,1))]
    x,y,i,Z=[],[],[],[];sc=r.choice(["plain","noisy","precise","wild","scale"])
    for u in range(U):
        m=int(r.integers(1,5));dt=np.round(r.uniform(.2,3,m),2);z=np.array([r.choice(l) for l in lev])
        rate=np.exp(.5*z.sum() if q else 0)
        if sc=="precise": dy=rate*dt*(1+10.0**-r.uniform(2,6)*r.normal(size=m))
        elif sc=="wild": dy=10.0**r.uniform(-4,3,m)
        else:
            sh={"plain":5,"noisy":.4,"scale":2}[sc]; dy=r.gamma(sh*dt*rate)/sh+1e-9
        if KIND=="W": dy=dy+(r.normal(size=m)*.3*(sc in("plain","noisy")))
        x+=[0,*np.cumsum(dt)];y+=[0,*np.cumsum(dy)];i+=[u]*(m+1);Z+=[z]*(m+1)
    x,y=np.array(x,float),np.array(y)
    if sc=="scale": k=10.0**r.uniform(-7,7);y=y*k;x=x*10.0**r.uniform(-5,5)
    return sc,x,y,np.array(i),np.array(Z)
def inc(x,y,i,Z):
    a=np.flatnonzero(np.diff(i)==0);return np.diff(x)[a],np.diff(y)[a],Z[a+1]
r=np.random.default_rng(seed);C=Counter();res=[];F,nll=(GammaProcess,nll_g) if KIND=="G" else (WienerProcess,nll_w)
for k in range(count):
    q=int([0,1,1,2][k%4]);sc,x,y,i,Z=make(r,q);u=r.random(20);dt,dy,s=inc(x,y,i,Z)
    if len(dt)<2+q or dy.sum()<=0 or (KIND=="G" and dy.min()<=0): continue
    if q and np.linalg.matrix_rank(np.c_[np.ones(len(s)),s])<q+1: continue
    s=(s-s.mean(0));sd=np.maximum(s.std(0),1e-9) if q else 1
    s=s/sd if q else np.zeros((len(dt),1))
    f=lambda g:nll(np.atleast_1d(g),dt,dy,s);
    if q==0: best=f([0.]);gb=np.zeros(1);pk=[]
    elif q==1:
        G=np.linspace(-25,25,161);v=np.array([f(g) for g in G]);pk=[]
        for j in range(161):
            if v[j]<=v[max(j-1,0)] and v[j]<=v[min(j+1,160)]:
                R=minimize_scalar(f,bounds=(G[max(j-1,0)],G[min(j+1,160)]),method="bounded",options=dict(xatol=1e-11));pk.append((R.fun,np.array([R.x])))
        pk.sort(key=lambda t:t[0]);best,gb=pk[0]
    else:
        G=np.linspace(-9,9,13);v=[(f(np.array([a,b])),a,b) for a in G for b in G];v.sort();pk=[]
        for _,a,b in v[:3]:
            R=minimize(f,[a,b],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=800));pk.append((R.fun,R.x))
        pk.sort(key=lambda t:t[0]);best,gb=pk[0]
    t0=time.time();par=None;gap=None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=F.fit(x,y,i,threshold=y.max()*3,Z=Z if q else None);tag=m.maximum;gap=getattr(m,"maximum_gap",None)
            gam=np.atleast_1d(m.gamma)*sd if q else np.zeros(1)
            if KIND=="G": 
                tau=dt*np.exp(np.asarray(Z[np.flatnonzero(np.diff(i)==0)+1]-np.atleast_1d(m.stress_ref))@np.atleast_1d(m.gamma)) if q else dt
                kk=m.alpha*tau;mine=float(np.sum(gammaln(kk)-kk*np.log(m.beta)-(kk-1)*np.log(dy)+m.beta*dy))
            else: mine=f(gam)
            prof=f(gam);se=None
            try: se=np.asarray(m.standard_errors(),float).tolist()
            except Exception as e: se=type(e).__name__
            par=(prof-best,mine-prof)
        except Exception as e: tag=type(e).__name__+": "+str(e)[:70];se=None
    dtm=time.time()-t0;C[q,sc,tag[:40]]+=1
    res.append((k,q,sc,tag,par,se,[str(z.message)[:60] for z in w],dtm))
    size=1e-9*(abs(best)+len(dt)+10)+ (1e-5 if sc=="precise" else 0)*0
    if tag=="verified" and par[0]>gap+size+1e-7*(sc=="precise"): print("FALSE VERIFIED",KIND,seed,k,q,sc,par,gap)
    if par and par[0]>1e-6+size and tag!="verified": print("LOWER",tag,KIND,seed,k,q,sc,par,"gam",gam,"best",gb,"warn",len(w))
    if tag.startswith("NoFinite") and best>-1e4: print("REFUSED?",KIND,seed,k,q,sc,best,tag)
    if NEW and q and not tag.startswith("NoFinite"):
        L=(pp.Gamma if KIND=="G" else pp.Wiener)(dt,dy,s);base=f(gb)
        pts=[gb+0]+[p[1] for p in pk[1:3]]
        for a,d in enumerate((1e-5,1e-3,.1,1.)):
            dr=np.array([1. if u[a]<.5 else -1.]) if q==1 else np.array([np.cos(7*u[a]),np.sin(7*u[a])]);lo,hi=0,20.
            for _ in range(45):
                md=(lo+hi)/2
                if f(gb+md*dr)-base>d: hi=md
                else: lo=md
            pts.append(gb+hi*dr)
        for p in pts:
            true=f(p)-base;o=pp.cover(L,p,4000 if q==1 else 20000);C["cover",q,"proven" if o.short_by is not None else "better" if o.better is not None else "none"]+=1
            if o.short_by is not None and o.short_by<true-size-1e-7*(sc=="precise"): print("COVER FALSE",KIND,seed,k,q,sc,true,o.short_by)
            if o.better is not None and f(o.better)>f(p)+size: print("BETTER WORSE",KIND,seed,k,f(o.better)-f(p))
print({str(a):b for a,b in sorted(C.items(),key=str)});
if OUT: pickle.dump(res,open(OUT,"wb"))
