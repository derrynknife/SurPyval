"""The variance of Turnbull's estimate beside counts written out row by row
in fractions-like high precision: random rows of every kind with counts and
ties. Seeds 0..399 fixed first."""
import warnings,sys,numpy as np,surpyval as sp
warnings.simplefilter("ignore")
bad=0; worst=0; neg=0; big=[]; haz=0; ran=0; lone=0
for s in range(400):
    r=np.random.default_rng([77,s]); m=int(r.integers(4,60)); g=int(r.integers(3,14))
    lo=r.integers(0,g,m).astype(float); hi=lo+r.integers(1,4,m); c=np.full(m,2)
    k=r.random(m); mix=r.dirichlet([1,1,1,1]).cumsum()
    c[k<mix[0]]=0; c[(k>=mix[0])&(k<mix[1])]=1; c[(k>=mix[1])&(k<mix[2])]=-1
    if s%3==0: hi=np.where(c==2,hi+r.choice([0,.5],m),hi)      # ages between the others
    hi=np.where((c==0)|(c==1),lo,hi); lo=np.where(c==-1,hi,lo); n=r.integers(1,5,m)
    if not np.any((c==2)|(c==-1)) or not np.any(c!=1): continue
    X=np.column_stack([lo,hi])
    for est in ("Kaplan-Meier","Nelson-Aalen","Fleming-Harrington"):
        try: M=sp.Turnbull.fit(X,c=c,n=n,turnbull_estimator=est,tol=1e-13,max_iter=20000)
        except Exception as e: print(s,est,type(e).__name__,str(e)[:90]); continue
        ran+=1; x=M.x; K=len(x); 
        # the mass of the pieces as the estimate has it, from the curve of the counts (KM of r, d)
        with np.errstate(all="ignore"): h=np.where(M.r>0,M.d/M.r,0.); 
        S=np.cumprod(np.where(M.r-M.d<1e-9*np.maximum(M.r,1),0.,1-h)) ; p=-np.diff(np.r_[1.,S]); rest=S[-1] if K else 1.
        P=np.r_[p,rest]; ends=np.r_[x,np.inf]; starts=np.r_[-np.inf,x]
        d=np.zeros(K+1); R=np.zeros(K+1)
        first=np.r_[True,ends[1:]!=ends[:-1]]; point=np.r_[False,(ends[1:]==ends[:-1])]
        for a,b,cc,nn in zip(lo,hi,c,n):
            if cc==1: R+=nn*((ends<=a)); continue               # at risk up to and with its age
            if cc==0: at=np.flatnonzero((ends==a)&point)[0]; d[at]+=nn; R[:at+1]+=nn; continue
            a=-np.inf if cc==-1 else a
            inside=((starts>=a)&(ends<=b)&~((starts==a)&(ends==a)))
            q=np.where(inside,P,0.); 
            if q.sum()<=0: lone+=1; q=np.where(inside,1.,0.)
            q=q/q.sum(); d+=nn*q; R+=nn*q[::-1].cumsum()[::-1]
        want=np.asarray(sp.Turnbull._compute_var(est,R[:K],d[:K])); got=np.asarray(M.greenwood)
        with np.errstate(all="ignore"):
            f=(S>1e-6)&np.isfinite(want)
            e=np.nanmax(np.abs(got[f]-want[f])/(1e-9+np.abs(want[f])),initial=0.)
            if np.any(~np.isfinite(got[f])): e=np.inf
        inc=np.diff(np.r_[0,got]); 
        if np.any(inc[np.isfinite(inc)]<-1e-9): neg+=1; print("falls",s,est,got)
        if e>1e-5: bad+=1; print("differs",s,est,"%.1e"%e,got[f][-3:],want[f][-3:])
        else: worst=max(worst,e)
        if est=="Kaplan-Meier":
            ok=(R[:K]>1e-6)&(S>1e-6); haz=max(haz,np.max(np.abs(d[:K]/np.where(R[:K]>0,R[:K],1)-h)[ok],initial=0))
        cb=np.asarray(M.cb(x[1:-1])) if K>2 else np.zeros((1,2)); 
        if np.any((cb[:,0]>cb[:,1])|(cb<0).any(1)|(cb>1).any(1)): print("bounds",s,est)
print("fits",ran,"differ",bad,"worst of the rest",worst,"variance falls",neg,"hazard d/r against the estimate's",haz,"rows without mass",lone)
