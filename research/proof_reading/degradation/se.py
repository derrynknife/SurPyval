import numpy as np,mpmath as mp,warnings;from surpyval.degradation import GammaProcess
mp.mp.dps=60;warnings.simplefilter("ignore")
r=np.random.default_rng(9)
for sc,e in(("rough",.5),("1e-3",1e-3),("1e-5",1e-5)):
  for q in(0,1):
    Z=np.repeat([0.,1.,2.5],6);x=np.tile(np.arange(6.),3);dy=1.3*np.exp(.4*Z*q)*np.maximum(1+e*r.normal(size=18),.05);dy[::6]=0;y=np.concatenate([np.cumsum(dy[a:a+6]) for a in(0,6,12)]);i=np.repeat([1,2,3],6)
    m=GammaProcess.fit(x,y,i,99.,Z=Z if q else None);D=[(mp.mpf(1),mp.mpf(float(y[a+1]))-mp.mpf(float(y[a])),mp.mpf(Z[a])) for a in range(17) if i[a]==i[a+1]]
    ref=mp.mpf(float(np.atleast_1d(m.stress_ref)[0])) if q else 0
    def f(*v):
        a,b=mp.exp(v[0]),mp.exp(v[1]);g=v[2] if q else 0;t=mp.mpf(0)
        for d,w,z in D: k=a*d*mp.exp(g*(z-ref));t+=mp.loggamma(k)-k*v[1]-(k-1)*mp.log(w)+b*w
        return t
    v=[mp.log(mp.mpf(m.alpha)),mp.log(mp.mpf(m.beta))]+([mp.mpf(float(np.atleast_1d(m.gamma)[0]))] if q else [])
    n=len(v);I=lambda j,k:tuple(int(j==l)+int(k==l) for l in range(n))
    H=mp.matrix(n,n)
    for a in range(n):
        for b in range(n): H[a,b]=mp.diff(f,tuple(v),I(a,b))
    cov=H**-1;s=[float(mp.sqrt(cov[a,a]))*(float(mp.exp(v[a])) if a<2 else 1) for a in range(n)]
    print(sc,q,m.maximum,"fit",np.asarray(m.standard_errors(),float),"exact",np.array(s))
