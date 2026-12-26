"""NegativeBinomial in windows: fits, times, the label "verified" against a search of my own, and where to_the_top ends."""
import sys,json,time,warnings,numpy as np,surpyval as sp
from scipy import stats,optimize
from surpyval.univariate.parametric import _negative_binomial_windows as W
seed,a,b,mode=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; out=[]; seen=[]
if hasattr(W,"to_the_top"):
    old=W.to_the_top
    def spy(dist,d,p):
        q=old(dist,d,p); from autograd import hessian,grad; import autograd.numpy as ag
        f=lambda t: dist._neg_ll_func(d,ag.exp(t[0]),1/(1+ag.exp(-t[1])),0.,0.,1.)
        T=lambda p:np.array([np.log(p[0]),np.log(p[1])-np.log1p(-p[1])])
        seen.append([[float(v) for v in p],[float(v) for v in q],float(f(T(p))-f(T(q))),[float(v) for v in np.linalg.eigvalsh(hessian(f)(T(q)))],float(np.max(np.abs(grad(f)(T(q)))))]); return q
    W.to_the_top=spy
def ll(t,x,c,n,tl,tr):
    r,p=np.exp(t[0]),1/(1+np.exp(-t[1])); p_=1-p if FLIP else p
    F=lambda k:stats.nbinom.cdf(k-1,r,p_); S=lambda k:stats.nbinom.sf(k-1,r,p_)
    with np.errstate(all="ignore"):
        v=np.where(c==0,stats.nbinom.logpmf(x-1,r,p_),np.where(c==1,np.log(np.where(np.isfinite(tr),F(np.where(np.isfinite(tr),tr,1))-F(x),S(x))),np.log(F(x)-np.where(tl>0,F(np.maximum(tl,1)),0))))
        w=np.where(np.isfinite(tr),F(np.where(np.isfinite(tr),tr,1))-np.where(tl>0,F(np.maximum(tl,1)),0),np.where(tl>0,S(np.maximum(tl,1)),1))
        z=float(np.sum(n*(v-np.log(w))))
    return z if np.isfinite(z) else -1e300
FLIP=False; m=sp.NegativeBinomial; g=m.sf(np.array([3.]),2.,.3)[0]; 
SH=1 if abs(m.sf(np.array([3.]),2.,.3)[0]-stats.nbinom.sf(2,2.,.3))<1e-9 else None
if SH is None:
    for FLIP in (False,True):
        for k in (2,3):
            if abs(g-stats.nbinom.sf(k,2.,.7 if FLIP else .3))<1e-9: SH=(FLIP,k)
if a==0: print("convention",SH,flush=True)
if isinstance(SH,tuple):
    FLIP,kk=SH
    if kk==3:
        _nb=stats.nbinom
        class Z: 
            cdf=staticmethod(lambda k,r,p:_nb.cdf(k+1,r,p)); sf=staticmethod(lambda k,r,p:_nb.sf(k+1,r,p)); logpmf=staticmethod(lambda k,r,p:_nb.logpmf(k+1,r,p))
        class stats: nbinom=Z
for i in range(a,b):
    r=np.random.default_rng([seed,i]); n=int(r.integers(5,40)); R,Pp=[(60,.94),(200,.97),(1000,.995),(30,.9)][int(r.integers(4))]
    x=r.negative_binomial(R,Pp,n)+1.; tl=np.where(r.random(n)<.5,np.minimum(x-1,r.integers(0,6,n)),0.); tr=np.where(r.random(n)<.4,x+r.integers(0,12,n),np.inf); c=r.choice([0,0,0,1,-1],n); c=np.where((c==1)&(x>=tr),0,c); c=np.where((c==-1)&(x<=tl+1),0,c); w=r.integers(1,4,n)
    t=time.time(); k=len(seen)
    with warnings.catch_warnings(record=True) as W_:
        warnings.simplefilter("always")
        try: M=sp.NegativeBinomial.fit(x,c=c,n=w,tl=np.where(tl>0,tl,-np.inf),tr=tr); res=[M.maximum,-float(M.neg_ll()),[float(v) for v in M.params],M.maximum_gap]
        except Exception as e: res=[type(e).__name__,None,str(e)[:100],None]
    t=time.time()-t; rec=[i,*res,[str(v.message)[:70] for v in W_],t,seen[k:]]
    if res[1] is not None and (mode=="search" or res[0]=="verified" or seen[k:]):
        f=lambda q:-ll(q,x,c,w,tl,tr); best=-np.inf; T=[np.log(res[2][0]),np.log(res[2][1])-np.log1p(-res[2][1])]
        for s in [T]+[[u,v] for u in (-2,0,2,5) for v in (-3,-1,1,3)]:
            o=optimize.minimize(f,s,method="Nelder-Mead",options=dict(maxiter=900,xatol=1e-9,fatol=1e-10)); best=max(best,-o.fun)
        rec+= [-f(T),best]
    out.append(rec)
json.dump(out,open(sys.argv[5],"w"))
