"""PromotionTime next to the edge, all five F0: label against the sign of the slope, and the message."""
import sys,warnings,numpy as np,surpyval as sp
from collections import Counter
from surpyval.univariate.parametric.fitters.promotion_time_proof import edge_of
np.seterr(all="ignore"); C=Counter(); shown=0
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    rng=np.random.default_rng([seed,64]); N=int(rng.choice([6,15,40])); x=np.round(rng.weibull(1.6,N)*10+.05,2); f=rng.random(N)<.7; unit=rng.choice([1,1e-6,1e6])
    if np.unique(x[f]).size<2: continue
    r=max(1,N//5)
    for F in ("Weibull","Rayleigh","Gamma","LogNormal","InverseGaussian"):
        D=sp.PromotionTime(getattr(sp,F)); mk=lambda T:(np.r_[x,np.full(r,T)]*unit,np.r_[f,np.zeros(r,bool)])
        S=lambda T:edge_of(D,*mk(T),np.ones(N+r)).slope; a,b=x.max()*.2,x.max()*4
        if not S(a)<0<S(b): continue
        for _ in range(60): m=(a+b)/2; a,b=(a,m) if S(m)>0 else (m,b)
        for d in (1e-2,1e-3,1e-4,1e-6,1e-9):
            for T in (b*(1+d),a*(1-d)):
                y,g=mk(T); s=S(T)
                with warnings.catch_warnings(record=True) as W:
                    warnings.simplefilter("always")
                    try: m=D.fit(y,c=1-g.astype(int)); w=m.maximum; E=edge_of(D,y,g,np.ones(y.size)); over=-m.neg_ll()-E.log_likelihood; ex=getattr(m,"maximum_exists",None)
                    except Exception as z: w=type(z).__name__; over=0; ex=None
                side="best" if s>1e-12 else "none" if s<-1e-12 else "level"; C[(F,side,w)]+=1
                if side=="best" and w in("no finite maximum","NoFiniteMaximumError") or side=="none" and w=="verified": print("WRONG",seed,F,d,s,w,over,ex)
                if w=="unverified" and shown<2: shown+=1; print("MESSAGE",F,s,[str(z.message) for z in W],m.params)
for k,v in sorted(C.items()): print(k,v)
