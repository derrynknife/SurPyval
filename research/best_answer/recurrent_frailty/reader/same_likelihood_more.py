# as rec1: regressions, clusters, windows, splines, event types and pooled rates
import warnings,numpy as np,collections,sys,time
import surpyval as sp
from surpyval.recurrent import CrowAMSAA,Duane,CoxLewis,HPP,SplineNHPP,ProportionalIntensityNHPP,CauseSpecificFrailty
from surpyval.recurrent import _frailty_proof as fp
from surpyval.utils.frailty_proof import Gamma
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([5,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); W=collections.defaultdict(float); err=collections.Counter()
while time.time()-t0<50:
    kind=["reg","tv","spline","cause","win","splinereg"][rng.integers(6)]; d=[CrowAMSAA,Duane,CoxLewis][rng.integers(3)]; fam=["gamma","lognormal","inverse_gaussian"][rng.integers(3)]
    late=rng.random()<.4 and "spline" not in kind; clus=rng.random()<.4; G=int(rng.integers(6,14)); x=[];i=[];c=[];Z=[];tl=[];e=[];win={}
    for g in range(G):
        T=float(rng.uniform(5,20)); s=float(rng.uniform(.5,3)) if late else 0.; n=rng.poisson(4*rng.gamma(1,1)); v=np.sort(rng.uniform(s,T,n)).round(3); z=rng.normal(size=2)
        if kind=="win": mid=T/2; v=v[(v<mid)|(v>mid+1)]; win[g]=[(0 if not late else s,mid),(mid+1,T)]
        if kind=="win": x+=list(v); i+=[g]*len(v); continue
        for a in list(v)+[T]:
            x.append(a);i.append(g);c.append(int(a==T));Z.append(z+(rng.normal(size=2) if kind=="tv" else 0));tl.append(s);e.append(None if a==T else "ab"[rng.integers(2)])
    kw=dict(cluster={g:g//2 for g in range(G)}) if clus and kind!="cause" else {}
    x,Z,i,c=map(np.array,(x,Z,i,c)); L=np.array(tl) if late else None
    try:
        if kind in("reg","tv"): m=ProportionalIntensityNHPP.fit(x,Z,i,c,tl=L,baseline=d,frailty=fam,**kw)
        elif kind=="spline": m=SplineNHPP().fit(x,i,c,frailty=fam,**kw)
        elif kind=="splinereg": m=ProportionalIntensityNHPP.fit(x,Z,i,c,baseline=SplineNHPP(),frailty=fam,**kw)
        elif kind=="win": m=d.fit(x,i,windows=win,frailty=fam,**kw)
        else: fam="gamma"; m=CauseSpecificFrailty.fit(x,Z,i,c,e=np.array(e,dtype=object),tl=L,baseline=[d,HPP][rng.integers(2)])
    except Exception as ex: err[kind,type(ex).__name__+str(ex)[:70]]+=1; continue
    p0=np.nan_to_num(np.asarray(m.params,float)); lik=m._lik
    if kind=="cause":
        f=fp.cause_histories(lik.h,lik.dists,lik.Z,lik.event_Z,np.arange(lik.Z.shape[1]))
        if f is None: C[kind,"no form",m.maximum]+=1; continue
        h,(span,*lines)=f; F=Gamma(h)
        def both(p):
            phi,_=fp._coordinates(h,lik.dists,lines,[p[b] for b,_ in lik.parts],[p[q] for _,q in lik.parts],span)
            return float(F.value(h.at(phi[None]),np.array([[p[-1]]]))[0]),-float(lik.value(p) if hasattr(lik,"value") else lik(p))
    else:
        f=fp.shared_histories(lik.dist,lik.layout,lik.Z)
        if f is None: C[kind,"no form",m.maximum]+=1; continue
        h,line=f; F=fp._LAWS[fam](h); k=lik.k
        def both(p): return float(F.value(h.at(np.r_[line.to(p[:k]),p[k+1:]][None]),np.array([[p[k]]]))[0]),-float(m._neg_ll(p))
    D=[]
    for _ in range(5):
        p=p0*np.exp(.05*rng.normal(size=len(p0))); p[-1 if kind=="cause" else k]=np.exp(rng.normal()); D.append(both(p))
    D=np.array(D); ok=np.isfinite(D).all(1); D=D[ok]; C[kind,m.maximum]+=1
    if len(D)>1: W[kind]=max(W[kind],np.ptp(D[:,0]-D[:,1])/(1+np.abs(D).max()))
    else: C[kind,"nothing to compare"]+=1
[print(*q) for q in sorted(C.items(),key=str)]; print(dict(W)); [print(*q) for q in err.items()]
