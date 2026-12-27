import numpy as np,warnings,sys; warnings.simplefilter("ignore")
import pytensor,pytensor.tensor as pt,pymc as pm,surpyval as sp
from surpyval.pymc import log_likelihood,censored_likelihood
rng=np.random.default_rng(12);n=30;x=5*rng.weibull(2.5,n)+.05;tl=x*rng.uniform(.1,.95,n)
for tag,kw in dict(plain={},late=dict(tl=tl),both=dict(tl=tl,tr=x+4)).items():
    v=[pt.dscalar(q) for q in("alpha","beta")]
    t=log_likelihood(sp.Weibull,x=x,alpha=v[0],beta=v[1],**kw)
    try: f=pytensor.function(v,[t,*pytensor.grad(t,v)],mode="JAX"); r=[float(q) for q in f(5.,2.5)]
    except Exception as e: r=type(e).__name__+": "+str(e)[:150].replace("\n"," ")
    print(sys.argv[1],tag,"JAX",r,flush=True)
    for s in sys.argv[2:]:
        with pm.Model():
            a,b=pm.HalfNormal("a",10),pm.HalfNormal("b",5); censored_likelihood(sp.Weibull,x=x,alpha=a,beta=b,**kw)
            try: o=pm.sample(200,tune=200,chains=1,cores=1,random_seed=1,progressbar=False,nuts_sampler=s); r=float(o.posterior["a"].mean())
            except Exception as e: r=type(e).__name__+": "+str(e)[:150].replace("\n"," ")
        print(sys.argv[1],tag,s,r,flush=True)
