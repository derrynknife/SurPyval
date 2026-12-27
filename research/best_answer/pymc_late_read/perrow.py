"""One parameter a row, only some rows far out: the sum is that of the rows one by one."""
import numpy as np,warnings,sys; warnings.simplefilter("ignore")
import pytensor,pytensor.tensor as pt,pymc as pm,surpyval as sp
from surpyval.pymc import log_likelihood
rng=np.random.default_rng(66)
def val(fam,names,par,x,c,n,tl,tr):
    v=[pt.dvector(q) for q in names]
    t=log_likelihood(fam,x=x,c=c,n=n,tl=tl,tr=tr,**dict(zip(names,v)))
    f=pytensor.function(v,[t,*pytensor.grad(t,v)]); return f
for fam,names,mk in ((sp.Weibull,("alpha","beta"),lambda m:(np.exp(rng.normal(1.5,1.,m)),rng.uniform(1,60,m))),(sp.Gumbel,("mu","sigma"),lambda m:(rng.normal(5,3,m),10**rng.uniform(-2,.5,m)))):
    worst=0;far=0;tot=0
    for rep in range(3):
        m=9; tl=np.round(rng.uniform(.5,8,m),2); x=np.round(tl+rng.exponential(.5,m)+.01,3); tr=np.where(rng.random(m)<.5,x+rng.exponential(1,m)+.01,np.inf); tl=np.where(rng.random(m)<.8,tl,-np.inf)
        c=rng.choice([0,1,-1],m); n=rng.integers(1,4,m)
        f=val(fam,names,None,x,c,n,tl,tr)
        one=[val(fam,names,None,x[[i]],c[[i]],n[[i]],tl[[i]],tr[[i]]) for i in range(m)] 
        for k in range(12):
            p=mk(m); g=f(*p); s=[one[i](*[q[[i]] for q in p]) for i in range(m)]
            tv=sum(float(q[0]) for q in s); sl=[np.array([q[1+j][0] for q in s]) for j in range(2)]
            e=[abs(float(g[0])-tv)/max(1,abs(tv))]+[np.max(np.abs(g[1+j]-sl[j])/np.maximum(1,np.abs(sl[j]))) for j in range(2)]
            if np.isfinite(tv): worst=max(worst,*e); tot+=1
            else: print("nonfinite",tv,float(g[0]))
    print(pm.__version__,fam.name,tot,"worst",worst,flush=True)
