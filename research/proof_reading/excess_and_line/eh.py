"""ExcessHazard against a profile over the coefficient written apart. Population rates are chosen for each unit through its age."""
import sys,warnings,pickle,time;import numpy as np
from collections import Counter
import surpyval as sp
seed,count=int(sys.argv[1]),int(sys.argv[2]);MODE=sys.argv[3] if len(sys.argv)>3 else "any";OUT=sys.argv[4] if len(sys.argv)>4 else None
NEW=hasattr(sp.ExcessHazard,"maximum_gap") or True
def prof(b,z,x,ev,p,cuts):
    """highest log-likelihood at each coefficient (rows of b), constants in"""
    E=np.r_[0,cuts,np.inf];D=np.maximum(np.clip(x[:,None],E[:-1],E[1:])-E[:-1],0);k=np.searchsorted(cuts,x);s=b@z.T
    tot=np.full(len(b),-float(p@x))
    for j in range(len(E)-1):
        w=D[:,j]>0;e=ev&(k==j);top=s[:,w].max(1);r=np.exp(np.minimum(s-top[:,None],0));T=r[:,w]@D[w,j];a=r[:,e];q=p[e]
        if not e.any(): continue
        lo,hi=np.zeros(len(b)),np.full(len(b),e.sum())/T
        for _ in range(100):
            m=.5*(lo+hi)
            with np.errstate(all="ignore"): up=(a/(q+m[:,None]*a)).sum(1)>T
            lo,hi=np.where(up,m,lo),np.where(up,hi,m)
        h=np.where(lo==0,0,.5*(lo+hi))
        with np.errstate(all="ignore"): tot+=np.log(q+h[:,None]*a).sum(1)-h*T
    return tot
r=np.random.default_rng(seed);C=Counter();res=[]
RT=[0.,.002,.02,.1,.2,.5,1.,4.]
for i in range(count):
    n=int(r.integers(4,16));K=int(r.integers(2 if MODE=="mixed" else 1,4));kind=r.choice(["two","three","normal","none"],p=[.35,.25,.3,.1])
    x=np.round(r.exponential(2,n)+.05,1 if r.random()<.4 else 3);x=np.clip(x,.1,9.5);c=(r.random(n)<.3).astype(int);c[0]=0
    pool=RT if MODE!="any" else (RT[1:] if r.random()<.8 else RT)
    age_i=r.choice(np.arange(1 if pool is not RT else 0,8),n)
    z=None if kind=="none" else (r.integers(0,2,n) if kind=="two" else r.integers(0,3,n) if kind=="three" else np.round(r.normal(size=n),2)).astype(float)
    cuts=np.sort(r.choice(np.unique(x),min(K-1,len(np.unique(x))-1),replace=False));cuts=cuts[cuts<x.max()]
    if MODE=="mixed" and len(cuts):
        f=int(r.integers(0,2));first=x<=cuts[0];conc=first if f else ~first
        age_i=np.where(conc,r.choice([0,7],n),r.choice([1,2,3,4,5,6],n))
    p=np.array(RT)[age_i];ev=c==0
    if z is not None and np.ptp(z)==0: continue
    table=sp.RateTable(RT,ages=np.arange(8)*10);
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=sp.ExcessHazard.fit(x,z if z is not None else np.zeros(n),c=c,rate_table=table,age=age_i*10.,breaks=cuts if len(cuts) else None);tag=m.maximum
        except Exception as e: tag=type(e).__name__+" "+str(e)[:50];m=None
    C[kind if tag=="verified" else "",tag]+=1
    Z=np.zeros((n,1)) if z is None else z[:,None]
    par=None if m is None else m.params.tolist();C["rate 0 beside others"]+=int(m is not None and np.any(m.rates==0) and not np.all(m.rates==0));res.append((i,kind,len(cuts)+1,tag,par,None if m is None else m._neg_ll,len(W)))
    if OUT: continue
    sd=Z.std() or 1;B=np.linspace(-40,40,1601)[:,None]/sd if z is not None else np.zeros((1,1));P=prof(B,Z,x,ev,p,cuts);j=int(np.argmax(P))
    if z is not None:
        lo,hi=B[max(j-1,0),0],B[min(j+1,1600),0]
        for _ in range(5): g=np.linspace(lo,hi,21)[:,None];v=prof(g,Z,x,ev,p,cuts);t=int(np.argmax(v));lo,hi=g[max(t-1,0),0],g[min(t+1,20),0]
        best,at=v[t],g[t,0]
    else: best,at=P[0],0
    lim=max(P[0],P[-1]) if z is not None else -np.inf
    if m is None:
        if tag.startswith("NoF") and best>lim+1e-7: print("GOOD REFUSED",seed,i,kind,cuts,tag,best-lim,at)
        if not tag.startswith("NoF"): print("ERR",seed,i,tag)
        continue
    ll=-m._neg_ll;short=best-ll
    if tag=="verified" and short>m.maximum_gap+1e-8: print("FALSE VERIFIED",seed,i,kind,cuts,short,m.maximum_gap,m.params,"best at",at)
    if tag=="verified" and z is not None and best<=lim+1e-10 and not np.all(m.rates==0): print("VERIFIED, BEST AT INFINITY",seed,i,kind,best-lim,m.params,m.maximum_gap)
    if tag!="verified" and short>1e-5: C["short",tag,"warned" if W else "silent"]+=1
    try: ck=m.maximum_check()
    except Exception as e: print("CHECK ERR",seed,i,type(e).__name__,str(e)[:80]);continue
    st=ck.status;C["check",tag,st]+=1;ex=m.maximum_exists
    if st=="proven" and short>1e-6+1e-8: print("FALSE CHECK",seed,i,kind,cuts,short,ck)
    if (ex is True or st in("proven",)) and z is not None and best<=lim+1e-10 and not np.all(m.rates==0): print("EXISTS WRONG",seed,i,kind,best-lim,st,ex,m.params)
    if (ex is False) and best>lim+1e-7: print("NONE WRONG",seed,i,kind,best-lim,st,ex)
if OUT: pickle.dump(res,open(OUT,"wb"))
print({str(a):b for a,b in sorted(C.items(),key=str)})
