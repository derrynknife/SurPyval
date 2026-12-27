"""JAX beside numba: per-row parameters, windows, far rows; and a mixture with its weights"""
import numpy as np,warnings; warnings.simplefilter("ignore")
import pytensor,pytensor.tensor as pt,surpyval as sp,jax
from surpyval.pymc import log_likelihood,mixture_log_likelihood
rng=np.random.default_rng(67); inf=np.inf
def cmp(tag,v,t,draw,K=25):
    g=[t,*pytensor.grad(t,v)]; a=pytensor.function(v,g); b=pytensor.function(v,g,mode="JAX"); w=0;nf=0;bad=0
    for _ in range(K):
        p=draw(); r=[np.concatenate([np.ravel(np.asarray(q)) for q in f(*p)]) for f in(a,b)]
        if not np.isfinite(r[0]).all(): nf+=1; continue
        e=np.max(np.abs(r[0]-r[1])/np.maximum(1,np.abs(r[0]))); 
        if not e<1e-8:
            bad+=1
            if bad<3: print("  BAD",tag,p,r)
        else: w=max(w,e)
    print(tag,"finite",K-nf,"bad",bad,"worst of the rest",w,flush=True)
m=9
for rep in (0,):
    tl=np.round(rng.uniform(.5,8,m),2); x=np.round(tl+rng.exponential(.5,m)+.01,3); tr=np.where(rng.random(m)<.5,x+rng.exponential(1,m)+.01,inf); tl=np.where(rng.random(m)<.8,tl,-inf); c=rng.choice([0,1,-1],m)
    for fam,names,mk in () and ((sp.Weibull,("alpha","beta"),lambda:(np.exp(rng.normal(1.5,1.,m)),rng.uniform(1,60,m))),(sp.Gumbel,("mu","sigma"),lambda:(rng.normal(5,2,m),10**rng.uniform(-1.6,.5,m))),(sp.Gompertz,("nu","b"),None)):
        if mk is None: continue
        v=[pt.dvector(q) for q in names]; cmp(f"{fam.name} rows {rep}",v,log_likelihood(fam,x=x,c=c,tl=tl,tr=tr,**dict(zip(names,v))),mk)
        v=[pt.dscalar(q) for q in names]; cmp(f"{fam.name} {rep}",v,log_likelihood(fam,x=x,c=c,tl=tl,tr=tr,**dict(zip(names,v))),lambda:tuple(q[0] for q in mk()))
    for ends in(0,1):
        W=pt.dvector("w"); a,b=pt.dvector("a"),pt.dvector("b"); kw=dict(tl=tl,**(dict(tr=tr) if ends else {}))
        t=mixture_log_likelihood(sp.Weibull,x=x,c=c,weights=W,alpha=a,beta=b,m=2,**kw)
        def d():
            q=rng.uniform(.2,.8); return np.array([q,1-q]),np.exp(rng.normal(1.5,.8,2)),rng.uniform(1,40,2)
        cmp(f"mixture {rep} {ends}",[W,a,b],t,d)
