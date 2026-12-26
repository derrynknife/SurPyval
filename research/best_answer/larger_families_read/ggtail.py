import sys,time,numpy as np,mpmath as mp
from surpyval.univariate.parametric import _generalized_gamma_censored as G
np.seterr(all='ignore'); mp.mp.dps=50
rng=np.random.default_rng([271,int(sys.argv[1])]); T=time.time(); worst=[]; n=0
def lower(k,g):   # log P(k,g) by its series; log Q by the continued fraction / complement, 50 digits
    s=t=mp.mpf(1)/k; j=0
    while t>s*mp.mpf(10)**-48: j+=1; t*=g/(k+j); s+=t
    return k*mp.log(g)-g-mp.loggamma(k)+mp.log(s)
def upper(k,g):
    if g<k+1 or g<30:
        d=mp.mp.dps; mp.mp.dps=50+int(abs(float(g))*.5)+20
        v=mp.log(-mp.expm1(lower(k,g))); mp.mp.dps=d; return v
    b=g+1-k; c=mp.mpf(10)**300; d=1/b; h=d
    for i in range(1,20000):
        a=-i*(i-k); b+=2; d=1/(a*d+b); c=b+a/c; q=d*c; h*=q
        if abs(q-1)<mp.mpf(10)**-45: break
    return k*mp.log(g)-g-mp.loggamma(k)+mp.log(h)
while time.time()-T<45:
    Q=float(10**rng.uniform(-2,2.5)); k=1/mp.mpf(Q)**2
    lg=float(rng.choice([rng.uniform(-12,9)/max(Q,.0)*1.0 if Q>1 else rng.normal(0,12), rng.normal(0,3)])); w=lg
    g=k*mp.exp(mp.mpf(Q)*mp.mpf(w))
    if g>1e5 or k>3000 and abs(w)>9: continue
    s,f=G._tails(np.array([w]),np.array([Q])); n+=1
    for got,fn,nm in ((s[0],upper,'S'),(f[0],lower,'F')):
        ex=fn(k,g)
        if not mp.isfinite(ex) or abs(ex)<mp.mpf(10)**-25: continue
        e=float(abs(mp.mpf(float(got))-ex)/abs(ex)) if np.isfinite(got) else np.inf
        # w itself carries eps |w| times the slope, allowed for apart
        sl=abs(float(mp.exp(k*mp.log(g)-g-mp.loggamma(k)-ex)))*Q*abs(w)*2.3e-16/abs(float(ex))
        worst.append((max(e-2*sl,0),nm,Q,w,float(ex),float(got)))
worst.sort(key=lambda v:-v[0] if np.isfinite(v[0]) else -1e9); print(n,'points; beyond 4e-13:',sum(v[0]>4e-13 for v in worst)); [print('  %.1e %s Q=%.5g w=%.6g exact %.12g got %.12g'%v) for v in worst[:12]]
