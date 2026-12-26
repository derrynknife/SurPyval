"""law_above_the_limit against the definition in many digits, on harder numbers
than its own test: rates 1e-6 to 1e6 (both signs where allowed), b to 4^-23,
short windows; error as a share of the size it allows for (1e-12)."""
import sys,numpy as np,mpmath as mp
import surpyval.utils.law_above_the_limit as A
from surpyval.utils.windowed_maximum_proof import Seen
sys.path.insert(0,"surpyval/tests/utils"); from test_law_above_the_limit import _term
INF=np.inf; mp.mp.dps=60; np.seterr(all="ignore")
for name,adds,link in(("Weibull",A._rising,"cloglog"),("LogNormal",A._gathered,"probit"),("windows",A._in_windows,"probit")):
    bad=[];c=nn=0
    for seed in range(150):
        r=np.random.default_rng([seed,90]); m=8; s=r.random(m); l=np.where(r.random(m)<.75,s*(1-10**r.uniform(-6,0,m)),-INF); kind=r.integers(0,3,m) if name!="windows" else np.zeros(m,int)
        e=np.where(kind==0,s,np.where(kind==1,s+(1-s)*10**r.uniform(-6,0,m),INF)); s=np.where((kind==1)&(r.random(m)<.4),l,s)
        eta=r.choice([-1,1],m)*10**r.uniform(-6,6,m) if name!="Weibull" else r.uniform(-14,14,m); R=np.full(m,INF)
        if name=="LogNormal": eta=np.where((kind==0)|(r.random(m)<.7),np.abs(eta),eta)
        if name=="windows":
            R=np.where(r.random(m)<.75,np.minimum(1,s+(1-s)*10**r.uniform(-6,0,m)),INF); l=np.where(np.isinf(R)&np.isinf(l),0,l); eta=np.where(np.isinf(R),np.abs(eta),eta); eta=np.where(np.isinf(l),-np.abs(eta),eta)
        ok=(s>l)|(kind==1); ok&=~((kind==0)&~(s>l)); ok&=~((kind==2)&~(s>l)); ok&=R>s
        S=Seen(s,e,l,R,np.eye(m),np.ones(m),1e-10,0.); b=4.**-int(r.integers(0,24)); t,size=adds(S,eta,b)
        for i in np.flatnonzero(ok):
            if not np.isfinite(t[i]): nn+=1; continue
            z=(abs(eta[i])/np.sqrt(b)+1)**2 if link=="probit" else np.exp(eta[i]+b)/b
            mp.mp.dps=int(min(60+z*.5 if z<3e3 else 0,2e3)) or 60
            if z>=3e3: c0=None
            if z>=3e3: continue
            try: x=_term(S,i,eta[i],b,link)
            except Exception: continue
            c+=1; err=abs(mp.mpf(float(t[i]))-x)/float(size[i])
            if err>1e-12: bad.append((float(err),seed,i,kind[i],eta[i],b,float(t[i]),float(x)))
    print(name,"compared",c,"not finite",nn,"over 1e-12 of the size",len(bad),sorted(bad,reverse=True)[:3])
