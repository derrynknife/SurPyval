"""Windows in which the support begins or ends: a copula's margin of a Uniform, a Beta4, a law with an offset (and zeros)."""
import numpy as np,surpyval as sp,mpmath as mp,warnings,collections; warnings.simplefilter("ignore"); mp.mp.dps=50
from surpyval.multivariate.parametric.copula._small_windows import _chance_between as C,_start_of
r=np.random.default_rng([281227,6]); W=collections.defaultdict(lambda:[0,0,0,None])
for i in range(3000):
    k=("Uniform","Beta4","Weibull offset","Weibull offset zeros","Gamma offset zeros","Beta4 end","Uniform end")[i%7]; g=float(r.uniform(.5,3)); b=float(r.choice([.6,1.3,1.7,2.4])); f0=float(r.choice([.2,.6])); d=10**r.uniform(-9,-2); w=float(r.uniform(.01,.4))*(d if i%2 else 1); end="end" in k
    try:
        if k.startswith("Uniform"): m=sp.Uniform.from_params([g,g+2.]); F=lambda t:min(max((t-g)/2,0),1); B=g+2
        elif k.startswith("Beta4"): m=sp.Beta4.from_params([b,1.7,g,g+2.] if not end else [1.7,b,g,g+2.]); aa,bb=(b,1.7) if not end else (1.7,b); F=lambda t:mp.betainc(aa,bb,0,min(max((t-g)/2,0),1),regularized=True); B=g+2
        elif k=="Weibull offset": m=sp.Weibull.from_params([1.,b],gamma=g); F=lambda t:-mp.expm1(-(max(t-g,0))**mp.mpf(b))
        elif k=="Weibull offset zeros": m=sp.Weibull.from_params([1.,b],gamma=g,f0=f0); F=lambda t:-mp.expm1(-(max(t-g,0))**mp.mpf(b))
        else: m=sp.Gamma.from_params([b,1.],gamma=g,f0=f0); F=lambda t:mp.gammainc(b,0,max(t-g,0),regularized=True)
    except Exception as e: W[k+" not allowed: "+str(e)[:80]][2]+=1; continue
    lo,hi=(B-d,B+w) if end else (g-w,g+d); s=_start_of(m)
    if not lo>s: W[k+" not this way (start %s)"%("known" if np.isfinite(s) else "")][2]+=1; continue
    ls=(lambda t:-np.asarray(m.Hf(t),float)) if hasattr(m,"Hf") else (lambda t:np.log(m.sf(t)))
    fn=lambda n:(lambda t,_:{"ff":m.ff,"hf":m.hf,"log_sf":ls,"log_df":lambda t:np.log(m.df(t)),"log_ff":lambda t:np.log(m.ff(t))}[n](t))
    v=float(C(np.array([lo]),np.array([hi]),fn,s)[0]); c=(F(mp.mpf(hi))-F(mp.mpf(lo)))*(1-mp.mpf(f0) if "zeros" in k else 1); e=abs(float(v-mp.log(c))) if np.isfinite(v) else np.inf; q=W[k]; q[2]+=1; q[1]+=e>1e-9
    if e>q[0]: q[0]=e; q[3]=(b,f0,g,lo,hi)
for k,q in sorted(W.items()): print(k,q[2],"median %.1e"%0 if 0 else "","worst %.1e"%q[0],"over 1e-9:",q[1],q[3])
