"""Theorems 12, 15 and 16: each ceiling by itself against members of its own range, in 40 digits."""
import sys, numpy as np, mpmath as mp, collections
from surpyval.multistate import _illness_proof as I, _two_way_proof as T
mp.mp.dps=40; rng=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); worst=collections.defaultdict(lambda:-np.inf)
def g(l,m,t):
    d=l-m; return t*mp.e**(-m*t) if abs(d*t)<mp.mpf(10)**-18 else (mp.e**(-m*t)-mp.e**(-l*t))/d
def term(k,l,m,p,t):
    if k=="aa": return -l*t
    if k=="ab": v=p*l*g(l,m,t)
    if k=="ad": v=1-mp.e**(-l*t)-p*l*g(l,m,t)
    if k=="ad_at": v=(1-p)*l*mp.e**(-l*t)+p*l*m*g(l,m,t)
    if k=="bb": return -m*t
    if k=="bd": v=1-mp.e**(-m*t)
    if k=="bd_at": v=m*mp.e**(-m*t)
    return mp.log(v) if v>0 else mp.mpf("-inf")
F=["aa","ab","ad","ad_at","bb","bd","bd_at"]
for _ in range(N):
    k=F[rng.integers(7)]; t=np.array([float(np.exp(rng.uniform(-3,3)))]); d=I.Seen(t,*[np.array([1.0 if f==k else 0.0]) for f in F])
    a=np.exp(rng.uniform(-5,3,2)); w=a*np.exp(rng.uniform(-8,2,2)); p=np.sort(rng.random(2)); 
    if rng.random()<.3: a[1]=a[0]; w[1]=w[0]
    if rng.random()<.2: p[0]=0.
    if rng.random()<.2: p[1]=1.
    lo=np.r_[a,p[0]]; hi=np.r_[a+w,p[1]]
    mid,_=I._at_middle(d,(lo+hi)[None]/2,(hi-lo)[None]/2); cor=I._at_corners(d,lo[None],hi[None])
    lo2,hi2=lo.copy(),hi.copy(); q=rng.random(3)
    if q[0]<.5: hi2[0]=np.inf
    if q[1]<.5: hi2[1]=np.inf
    if q[2]<.3: lo2[rng.integers(2)]=0.
    inf=I._at_corners(d,lo2[None],hi2[None])
    for z in range(12):
        c=rng.integers(0,3,3)/2 if z<7 else rng.random(3); v=lo+c*(hi-lo); L=term(k,*map(mp.mpf,map(float,v)),mp.mpf(float(t[0])))
        worst["middle",k]=max(worst["middle",k],float(L-mp.mpf(float(mid[0])))) if np.isfinite(mid[0]) else worst["middle",k]
        worst["corner",k]=max(worst["corner",k],float(L-mp.mpf(float(cor[0]))))
        top=np.where(np.isinf(hi2),np.maximum(lo2,.01)*np.exp(rng.uniform(0,9,3)),hi2); v=lo2+c*(top-lo2)
        if v[0]>0 and v[1]>0:
            L=term(k,*map(mp.mpf,map(float,v)),mp.mpf(float(t[0])))
            if not np.isnan(inf[0]): worst["no end",k]=max(worst["no end",k],float(L-mp.mpf(float(inf[0]))))
    # two states: each cell by itself
    j=rng.integers(4); seen=np.zeros((2,4)); seen[0,j]=1; 
    if rng.random()<.5: seen[1]=rng.integers(0,3,4)
    tw=T.TwoWay(np.exp(rng.uniform(-2,2,2)),seen); s0=float(np.exp(rng.uniform(-6,4))); s1=s0*float(np.exp(rng.uniform(1e-4,3)))
    for name,(x,y) in {"both":(s0,s1),"from 0":(0.,s1),"to inf":(s0,np.inf)}.items():
        top=T.TwoWay.ceilings(tw,np.array([x]),np.array([y]))[0]
        for z in range(8):
            s=(x if z<2 else y if z<4 else x+(y-x)*rng.random()) if np.isfinite(y) else x*np.exp(rng.uniform(0,6)*(z>2)); s=max(s,1e-9)
            pi=mp.mpf(float(rng.random() if z%2 else rng.choice([1e-9,.5,1-1e-9]))); S=mp.mpf(float(s)); L=mp.mpf(0)
            for tt,r in zip(tw.t,seen):
                f=1-mp.e**(-S*mp.mpf(float(tt)))
                for n,v in zip(r,(1-pi*f,pi*f,(1-pi)*f,1-(1-pi)*f)):
                    if n: L+=int(n)*mp.log(v)
            worst["two",name]=max(worst["two",name],float(L-mp.mpf(float(top))))
for a,b in sorted(worst.items(),key=str): print(a,"most above its ceiling: %.2e"%b)
