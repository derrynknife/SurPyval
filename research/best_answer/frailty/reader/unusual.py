"""Unusual data, every frailty fit: python unusual.py OUT"""
import json, sys, time, warnings, numpy as np, surpyval as sp
from surpyval.univariate.regression import frailty
from surpyval import *
np.seterr(all="ignore"); inf=np.inf
import surpyval.univariate.regression.frailty as fr
F={}
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
for d in ("Weibull","Exponential"):
    for fam in ("gamma","lognormal","inverse_gaussian","positive_stable"): F[d[:3]+"-"+fam]=lambda x,Z,c,g,d=d,fam=fam: FrailtyFitter.create(getattr(sp,d),fam).fit(x,Z=Z,c=c,groups=g)
try:
    from surpyval import CoxFrailty; F["Cox"]=lambda x,Z,c,g: CoxFrailty.fit(x,Z=Z,c=c,groups=g)
except ImportError: pass
def sets():
    for s in range(3):
        rng=np.random.default_rng([s,91]); N=24; g=np.repeat(np.arange(8),3); Z=np.round(rng.normal(size=N),2)
        u=rng.gamma(2,.5,8)[g]; x=np.round((rng.exponential(size=N)/u*np.exp(-.5*Z))**(1/1.5)*10,2)+.01; tau=np.quantile(x,.7); c=(x>tau)*1; y=np.minimum(x,tau)
        yield f"plain{s}",y,Z,c,g
        yield f"noZ{s}",y,None,c,g
        yield f"small{s}",y*1e-6,Z,c,g
        yield f"large{s}",y*1e6,Z,c,g
        yield f"ones{s}",y,Z,c,np.arange(N)
        yield f"onegroup{s}",y,Z,c,np.zeros(N,int)
        k=np.ones(N,int); k[int(rng.integers(N))]=0; yield f"onefailure{s}",y,Z,k,g
        yield f"onefailurenoZ{s}",y,None,k,g
        yield f"rounded{s}",np.ceil(y/5)*5,Z,c,g
        gg=np.repeat(np.arange(12),2); e=np.repeat(np.round(rng.weibull(1.5,12)*10+1,1),2)
        yield f"tied{s}",e,None,np.zeros(N,int),gg
        yield f"tiedZ{s}",e,Z,np.zeros(N,int),gg
        ct=np.tile([0,0,1],8); et=np.repeat(np.round(rng.weibull(1.5,8)*10+1,1),3); yield f"tiedrun{s}",et,Z,ct,g
        ee=y.copy(); w=c==0; end=np.full(N,20.); yield f"failend{s}",np.where(w&(rng.random(N)<.99),20.,y),Z,c,g
        q=np.array([[a,a] if k2==0 else [np.floor(a),np.floor(a)+2] for a,k2 in zip(y,rng.integers(0,3,N))]); cc=np.where(q[:,0]==q[:,1],0,2); cc[c==1]=1; q[c==1]=np.c_[y,y][c==1]
        yield f"interval{s}",q,Z,cc,g
        yield f"intervalsmall{s}",q*1e-6,Z,cc,g
        yield f"foundfailed{s}",y,Z,np.where(rng.random(N)<.5,-1,1),g
        yield f"intervalones{s}",q,Z,cc,np.arange(N)
        yield f"intervaltied{s}",np.c_[e,e+1],None,np.full(N,2),gg
    a=np.full(12,5.); g=np.repeat(np.arange(4),3)
    yield "alike",a,None,np.zeros(12,int),g
    yield "alikerun",a,None,np.tile([0,1,1],4),g
    yield "alikeint",np.c_[a,a+1],None,np.full(12,2),g
    yield "sep",np.array([[1,2],[1,2],[3,4],[3,4.]]),np.array([1,1,0,0.]),np.full(4,2),np.array([0,1,0,1])
    yield "sepexact",np.array([1,1,3,3.]),np.array([1,1,0,0.]),np.zeros(4,int),np.array([0,1,0,1])
out=open(sys.argv[1],"w"); pick=sys.argv[2:] 
for name,x,Z,c,g in sets():
    for f,fit in F.items():
        if pick and hash(name)%1: pass
        if f=="Cox" and x.ndim==2: continue
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m=fit(x,None if Z is None else Z[:,None],c,g); r=dict(ll=-float(m.neg_ll()) if callable(getattr(m,"neg_ll",None)) else -float(m._neg_ll),max=m.maximum,theta=float(m.theta),p=np.asarray(m.params).tolist())
            except Exception as e: r=dict(err=type(e).__name__,msg=str(e))
        r.update(name=name,f=f,t=time.time()-t,w=sorted({str(w.message) for w in W})); out.write(json.dumps(r)+"\n"); out.flush()
