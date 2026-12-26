import sys,warnings;import numpy as np;from collections import Counter
from scipy.special import gammaln,gammainc
from scipy.optimize import minimize
from surpyval.degradation import GammaProcess
from surpyval.degradation import _zero_proof as zp, process_models as pm
r=np.random.default_rng(int(sys.argv[1]));C=Counter()
def nll(v,dt,dy,s,de):
    k=np.exp(v[0]+(s@v[2:] if len(v)>2 else 0))*dt;z=dy==0;b=v[1]
    with np.errstate(all="ignore"):
        kp,yp=k[~z],dy[~z];a=np.sum(gammaln(kp)-kp*b-(kp-1)*np.log(yp)+np.exp(b)*yp)
        kz=k[z];x=np.exp(b)*de;P=gammainc(kz,x);lp=np.where(P>1e-290,np.log(np.maximum(P,1e-300)),kz*np.log(x)-x-gammaln(kz+1)-np.log1p(-x/(kz+1)))
        q=a-lp.sum()
    return q if np.isfinite(q) else 1e300
def srch(dt,dy,s,de,q,r):
    out=[]
    m=np.log(dt.sum()/dy.sum())
    for st in range(7):
        x=np.r_[r.uniform(-3,5),0,r.normal(size=q)*2];x[1]=x[0]+m
        for _ in range(3): R=minimize(nll,x,args=(dt,dy,s,de),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=1500));x=R.x
        out.append((R.fun,R.x))
    return min(out,key=lambda t:t[0])
for k in range(int(sys.argv[2])):
    q=k%3>0;U=int(r.integers(1,5)) if not q else int(r.integers(2,6));x,y,i,Z=[],[],[],[];res=float(r.choice([.1,.5,1.]));sh=10**r.uniform(-1,1.5)
    for u in range(U):
        m=int(r.integers(1,7));dt=r.integers(1,4,m).astype(float);z=float(r.integers(0,3));dy=np.floor(r.gamma(sh*dt)*r.choice([.3,1])/sh/res*np.exp(.4*z*q))*res
        x+=[0,*np.cumsum(dt)];y+=[0,*np.round(np.cumsum(dy),3)];i+=[u]*(m+1);Z+=[z]*(m+1)
    x,y,i,Z=map(np.array,(x,y,i,Z));a=np.flatnonzero(np.diff(i)==0);dt,dy,s=np.diff(x)[a],np.diff(y)[a],Z[a+1]
    dy=np.where(np.abs(dy)<1e-9,0,dy);u=r.random(8)
    if not (dy==0).any() or (dy>0).sum()<1 or (q and np.unique(s).size<2): continue
    sc=(s-s.mean())[:,None];given=res if r.random()<.5 else None;de=given or dy[dy>0].min()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=GammaProcess.fit(x,y,i,threshold=99.,Z=Z if q else None,resolution=given);tag=m.maximum
        except Exception as e: tag=type(e).__name__+" "+str(e)[:110]
    b,v=srch(dt,dy,sc,de,int(q),np.random.default_rng(k));C[bool(q),tag[-40:] if "NoF" in tag else tag[:60]]+=1
    edge=np.max(np.abs(v))>11
    if tag.startswith("NoF"):
        if not edge: print("REFUSED, interior",sys.argv[1:],k,q,tag[:200],b,v,list(dt),list(dy),list(s),de)
        continue
    if "Error" in tag: continue
    lam=m.stress_ref if q else 0;g=float(np.atleast_1d(m.gamma)[0]) if q else 0.
    p=np.r_[np.log(m.alpha)+g*(s.mean()-(float(np.atleast_1d(lam)[0]) if q else 0)),np.log(m.beta),[g] if q else []]
    f=nll(p,dt,dy,sc,de)
    if f>b+1e-6: print("LOWER",tag,k,q,f-b,p,v,"warn",len(W),"exists",m._maximum_exists())
    if edge and tag not in("no finite maximum",): C["edge but fitted",tag,str(m._maximum_exists())]+=1
    if not q and tag!="no finite maximum":
        pr=m._maximum_proof();C["proof",pr["maximum"],pr.get("missing","")]+=1
        if pr["maximum"]=="verified" and f-b>pr["maximum_gap"]+1e-8: print("FALSE PROOF",k,f-b,pr)
        for j,d in enumerate((1e-5,1e-3,.1,1)):
            th=2*np.pi*u[j];e=np.array([np.cos(th),np.sin(th)]);lo,hi=0,8.
            for _ in range(45):
                md=(lo+hi)/2
                if nll(v+md*e,dt,dy,sc,de)-b>d: hi=md
                else: lo=md
            w=v+hi*e;gp=zp.prove_zeros(dt,dy,de,tuple(np.exp(w)),pm._log_below,most=8000);C["moved","proven" if gp is not None and gp<=1e-6 else "no"]+=1
            if gp is not None and gp<nll(w,dt,dy,sc,de)-b-1e-8: print("MOVED PROVEN",k,d,gp)
print({str(a):b for a,b in sorted(C.items(),key=str)})
