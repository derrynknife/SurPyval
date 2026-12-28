"""The log chance of a window that begins at 0 or just after, of lives with zeros, as a copula takes it, beside 60 digits."""
import numpy as np,surpyval as sp,mpmath as mp,warnings,collections; warnings.simplefilter("ignore"); mp.mp.dps=60
from surpyval.multivariate.parametric.copula._small_windows import _chance_between as C
D={"Weibull":(lambda r:[10**r.uniform(-1,1),float(r.choice([.06,.1,.2,.4,.7,1.3,2.2,5.5]))],lambda t,p:-mp.expm1(-(t/p[0])**p[1])),
"Gamma":(lambda r:[float(r.choice([.06,.2,.7,1.3,2.6])),10**r.uniform(-1,1)],lambda t,p:mp.gammainc(p[0],0,p[1]*t,regularized=True)),
"LogLogistic":(lambda r:[10**r.uniform(-1,1),float(r.choice([.1,.4,1.3,2.6]))],lambda t,p:1/(1+(p[0]/t)**p[1])),
"ExpoWeibull":(lambda r:[10**r.uniform(-1,1),float(r.choice([.5,1.3,2.1])),float(r.choice([.3,.8,1.7]))],lambda t,p:(-mp.expm1(-(t/p[0])**p[1]))**p[2]),
"LogNormal":(lambda r:[r.uniform(-1,1),float(r.choice([.4,1,3]))],lambda t,p:mp.erfc(-(mp.log(t)-p[0])/p[1]/mp.sqrt(2))/2),
"Rayleigh":(lambda r:[10**r.uniform(-1,1)],lambda t,p:-mp.expm1(-(t/p[0])**2/2)),"Exponential":(lambda r:[10**r.uniform(-1,1)],lambda t,p:-mp.expm1(-p[0]*t)),
"Beta":(lambda r:[float(r.choice([.2,.7,1.3,2.4])),float(r.uniform(.5,4))],lambda t,p:mp.betainc(p[0],p[1],0,t,regularized=True)),
"Gompertz":(lambda r:[r.uniform(-2,2),10**r.uniform(-1,1)],lambda t,p:-mp.expm1(-p[1]*mp.expm1(p[0]*t)/p[0])),
"BirnbaumSaunders":(lambda r:[r.uniform(.3,3),10**r.uniform(-1,1)],lambda t,p:mp.erfc(-(mp.sqrt(t/p[1])-mp.sqrt(p[1]/t))/p[0]/mp.sqrt(2))/2)}
r=np.random.default_rng([281227,5]); W=collections.defaultdict(lambda:[0,0,None,0])
for i in range(3000):
    nm=list(D)[i%len(D)]; d,F=D[nm]; p=d(r); f0=float(r.choice([.02,.2,.6,.9])); hi=10**r.uniform(-14,-1); lo=0. if i//len(D)%3 else hi*r.uniform(0,.9)
    m=getattr(sp,nm).from_params(p,f0=f0); q=[mp.mpf(float(v)) for v in p]
    ls=(lambda t:-np.asarray(m.Hf(t),float)) if hasattr(m,"Hf") else (lambda t:np.log(m.sf(t)))
    fn=lambda n:(lambda t,_:{"ff":m.ff,"hf":m.hf,"log_sf":ls,"log_df":lambda t:np.log(m.df(t)),"log_ff":lambda t:np.log(m.ff(t))}[n](t))
    g=float(C(np.array([lo]),np.array([hi]),fn,-np.inf)[0]); c=F(mp.mpf(hi),q)-(F(mp.mpf(lo),q) if lo else 0)
    if c<=mp.mpf(10)**-250: continue
    e=abs(float(g-mp.log((1-mp.mpf(f0))*c))) if np.isfinite(g) else np.inf; k=(nm,"from 0" if lo==0 else "after 0"); w=W[k]; w[3]+=1; w[1]+=e>1e-9
    if e>w[0]: w[0]=e; w[2]=(p,f0,lo,hi)
for k,w in sorted(W.items()): print(k,w[3],"worst %.1e"%w[0],"over 1e-9:",w[1],w[2])
