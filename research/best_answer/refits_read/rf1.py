# plain fits, and bootstrap refits, beside dev. seeds 0..79 fixed first
import warnings; warnings.simplefilter("ignore")
import numpy as np, sys, pickle, time
from surpyval import CoxFrailty, CoxMixedEffects
o={}; tb=tp=0
for s in range(int(sys.argv[2]),80,2):
    r=np.random.default_rng([102,s]); G=int(r.choice([3,6,12,25])); m=int(r.choice([2,5,10])); n=G*m; g=r.permutation(np.repeat(np.arange(G),m)); Z=r.normal(size=(n,1)); sd=r.choice([0,0,.1,.4,1.,3.]); b=sd*r.normal(size=G)
    x=r.weibull(1.3,n)*np.exp(-.5*Z[:,0]-b[g]); c=(r.random(n)<r.choice([0,.3,.6])).astype(int)
    if s%4==0: x=np.ceil(5*x/np.median(x))
    kw={}
    if s%7==0: kw["n"]=r.integers(1,4,n)
    for nm,f in(("F",lambda:CoxFrailty.fit(x,Z,c=c,groups=g,family="lognormal",**kw)),("M",lambda:CoxMixedEffects.fit(x,Z,c=c,groups=g,**kw))):
        t=time.time()
        try: q=f()
        except Exception as e: o[s,nm]=repr(e)[:80]; continue
        tp+=time.time()-t; pv=np.asarray(q._param_vector(),float); t=time.time()
        try: R=q._cluster_bootstrap().refits(25,1).fits; rv=[(np.asarray(h._param_vector(),float),) for h in R]
        except Exception as e: rv=repr(e)[:80]
        tb+=time.time()-t; o[s,nm]=(pv,rv)
pickle.dump((o,tp,tb),open(sys.argv[1],"wb"))
