import numpy as np,mpmath as mp,time,surpyval as sp
from surpyval.univariate.parametric.fitters.promotion_time_proof import edge_of
mp.mp.dps=60; rng=np.random.default_rng(60601); T=time.time(); N={}; bad=[]; near={}
def root(f,a0):
    lo=hi=mp.mpf(a0)
    lo,hi=lo*(1-mp.mpf(10)**-6),hi*(1+mp.mpf(10)**-6)
    while f(hi)>0: hi*=2
    while f(lo)<0: lo/=2
    for _ in range(190):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    return lo
while time.time()-T<50:
    F=str(rng.choice(['Gamma','LogNormal','Weibull','InverseGaussian','Rayleigh'])); k=int(rng.integers(2,6)); sp_=10.**rng.uniform(-9,1.5)
    x=np.exp(rng.normal(0,1,k)*sp_) if sp_>1e-3 else 1+rng.uniform(0,1,k)*sp_
    x=x*10.**rng.uniform(-3,3); f=rng.random(k)<.6; f[:2]=True; n=rng.integers(1,9,k).astype(float)
    if np.unique(x[f]).size<2 or not np.isfinite(x).all(): continue
    e=edge_of(sp.PromotionTime(getattr(sp,F)),x,f,n)
    X=[mp.mpf(float(v)) for v in x]; U=[v/max(X) for v in X]; Y=[mp.log(u) for u in U]; W=[mp.mpf(float(v)) for v in n]; R=sum(w for w,q in zip(W,f) if q)
    if F=='InverseGaussian':
        def I0(p,u): return mp.sqrt(mp.pi/p)*mp.erfc(mp.sqrt(p/u))*mp.exp(p)
        def Iu(p,u): return (2*mp.sqrt(u)*mp.exp(-p/u)-2*mp.sqrt(mp.pi*p)*mp.erfc(mp.sqrt(p/u)))*mp.exp(p)
        def Ii(p,u): return I0(p,u)/(2*p)+mp.exp(p-p/u)/mp.sqrt(u)/p
        S=sum(w/u for w,u,q in zip(W,U,f) if q)
        g=lambda p: R*sum(w*Ii(p,u) for w,u in zip(W,U))/sum(w*I0(p,u) for w,u in zip(W,U))-S
        try: from surpyval.univariate.parametric.fitters.promotion_time_proof import _levy; p0=_levy(np.array(x)/x.max(),np.where(f,n,0.),n)[1]
        except Exception: continue
        if p0>1e14: continue
        mp.mp.dps=60; p=root(g,p0); c=R/sum(w*I0(p,u) for w,u in zip(W,U)); up=[w*c*Iu(p,u) for w,u in zip(W,U)]; dn=[w*u for w,u,q in zip(W,U,f) if q]
    else:
        sy=sum(w*y for w,y,q in zip(W,Y,f) if q); a=mp.mpf(2)
        if F!='Rayleigh': a=root(lambda a: R/a+sy-R*sum(w*mp.exp(a*y)*y for w,y in zip(W,Y))/sum(w*mp.exp(a*y) for w,y in zip(W,Y)),1)
        c=R/sum(w*mp.exp(a*y) for w,y in zip(W,Y)); H=[c*mp.exp(a*y) for y in Y]
        if F=='LogNormal': G=[y*y for y in Y]; M=[y*y-2*y/a+2/a**2 for y in Y]
        else: m={'Rayleigh':2,'Weibull':a}.get(F,1); G=[mp.exp(m*y) for y in Y]; M=[a*mp.exp(m*y)/(a+m) for y in Y]
        up=[w*h*q for w,h,q in zip(W,H,M)]; dn=[w*q for w,q,z in zip(W,G,f) if z]
    s=(sum(up)-sum(dn))/(sum(up)+sum(dn)); N[F]=N.get(F,0)+1; got=e.slope
    if abs(got)>1e-12 and got*float(s)<=0: bad.append((F,got,float(s),x.tolist(),f.tolist(),n.tolist()))
    near[F]=max(near.get(F,0),abs(got-float(s)))
print('slope sign',N,'largest error',near,'wrong sign decided',len(bad)); [print('  ',b) for b in bad[:6]]
