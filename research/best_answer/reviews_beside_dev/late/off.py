"""Runs off or not, by model, frailty and scale of age: what is said, and the smallest over the groups of the largest H at entry of one unit at frailty 1."""
import numpy as np,warnings,surpyval as sp,sys,json
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
part=int(sys.argv[1]); out=open(sys.argv[2],"w"); LAWS=["gamma","lognormal","inverse_gaussian","positive_stable"]; D=[sp.Exponential,sp.Weibull,sp.LogNormal,sp.Gamma]
T0=1+np.array([.05,.1,.1,.2,.3,.5,1,3,20,60]); sets=[("issue",T0,np.arange(10),np.ones(10))]
for s in range(5):
    r=np.random.default_rng([9002,s]); G=int([10,10,30,12,40][s]); k=int([1,3,1,2,1][s]); g=np.repeat(np.arange(G),k); th=[2,2,1,.5,2][s]; a=np.array([1.,1.,1.,.3,.1])[s]; u=r.gamma(1/th,th,20000*k//k); U=u[r.random(u.size)<np.exp(-k*a*u)][:G]; sets.append((f"sim{s}",a+r.exponential(1,G*k)/U[g],g,np.full(G*k,a)))
for si,(nm,x,g,tl) in enumerate(sets):
    if si%2!=part: continue
    for sc in (1.,1e-6,1e6):
        for d in D:
            for l in LAWS+["CR"]:
                if l=="CR" and d is sp.Gamma: continue
                with warnings.catch_warnings(record=True) as W:
                    warnings.simplefilter("always")
                    try: 
                        m=(sp.CompetingRisksFrailty.fit(x*sc,None,np.where(np.arange(x.size)%2,"a","b"),groups=g,tl=tl*sc,distribution=d) if l=="CR" else FrailtyFitter.create(d,l).fit(x*sc,groups=g,tl=tl*sc))
                    except Exception as e: out.write(json.dumps([nm,sc,d.name,l,"REF "+str(e)[:80]])+"\n"); continue
                p=np.asarray(m.params,float)
                if l=="CR": q=p[:-1].reshape(2,-1); H=sum(d.Hf(tl*sc,*z) for z in q)
                else: H=d.Hf(tl*sc,*p[:-1])
                low=min(H[g==j].max() for j in np.unique(g))
                out.write(json.dumps([nm,sc,d.name,l,m.maximum,float(low),float(m._neg_ll),p.tolist(),[str(w.message)[:70] for w in W]])+"\n"); out.flush()
