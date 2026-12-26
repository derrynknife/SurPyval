"""Large groups that hardly differ: a real, ordinary best fit with every group's summed hazard at entry above 1e4."""
import numpy as np,warnings,surpyval as sp
r=np.random.default_rng(9003)
def go(nm,f,cb=False):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=f()
        except Exception as e: print(nm,"!",type(e).__name__,str(e)[:150]); return
        try: ci=[np.round(m.param_cb(p),5).tolist() for p in ("failure_rate",)] if cb else ""
        except Exception as e: ci=str(e)[:80]
    print(nm,"params",np.round(m.params,6),"ll %.4f"%-m._neg_ll,m.maximum,[str(w.message)[:200] for w in W if "aximum" in str(w.message)],ci,flush=True); return m
for G,N,rate in ((8,30000,.1),(8,2000,.1),(8,11000,.1)):
    g=np.repeat(np.arange(G),N); x=10+r.exponential(1,G*N)/rate; print("true rate",rate,"units a group",N,"H at entry of a unit",rate*10,"of a group",rate*10*N)
    go(" Exponential",lambda:sp.ExponentialFrailty.fit(x,groups=g,tl=10.))
    go(" Weibull",lambda:sp.WeibullFrailty.fit(x,groups=g,tl=10.))
    go(" competing",lambda:sp.CompetingRisksFrailty.fit(x,None,np.where(np.arange(x.size)%2,"a","b"),groups=g,tl=10.,distribution=sp.Exponential))
    if N==200: go(" counts n=100",lambda:sp.ExponentialFrailty.fit(x,groups=g,tl=10.,n=np.full(x.size,100)))
    go(" plain Exponential, no frailty",lambda:sp.Exponential.fit(x,tl=10.))if 0 else print(" plain rate",1/np.mean(x-10))
# censored fleet: 8 plants, 50,000 cars each, 5% fail
G,N=8,50000; g=np.repeat(np.arange(G),N); t=20+r.exponential(1,G*N)/.02; c=(t>25).astype(int); x=np.where(c,25,t); print("fleet, true rate 0.02, H of a unit .4")
go(" Exponential",lambda:sp.ExponentialFrailty.fit(x,c=c,groups=g,tl=20.)); print(" plain rate",(c==0).sum()/np.sum(x-20))
