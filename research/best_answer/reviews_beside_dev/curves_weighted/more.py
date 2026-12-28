import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__[:22])
r=np.random.default_rng([281228,43]); x=r.weibull(1.5,30)*10; w=np.exp(r.normal(0,1,30)); x2=r.weibull(1.5,30)*9
try:
    a,b=sp.KaplanMeier.fit(x,w=w),sp.KaplanMeier.fit(x2,w=w); d=(sp.sf_diff if hasattr(sp,"sf_diff") else None)
    if d: q=d(a,b,float(np.sort(np.r_[x,x2])[-6])); print("sf_diff",q)
    va=[m.greenwood[np.searchsorted(m.x,np.sort(np.r_[x,x2])[-6],side="right")-1] for m in(a,b)]; print("se by hand",np.sqrt(sum((m.sf(np.sort(np.r_[x,x2])[-6])**2*v) for m,v in zip((a,b),va))))
except Exception as e: print(type(e).__name__,e)
for N,tie in((2000,0),(20000,0),(20000,1),(100000,2)):
    r=np.random.default_rng(1); x=r.exponential(1,N); x=np.ceil(x*3) if tie==1 else np.minimum(np.ceil(x*20),20) if tie==2 else x; w=np.exp(r.normal(0,.7,N)); e=np.where(r.uniform(size=N)<.5,"a","b").astype(object)
    for l,f in(("KM",lambda:sp.KaplanMeier.fit(x,w=w)),("FH",lambda:sp.FlemingHarrington.fit(x,w=w)),("AJ",lambda:sp.CompetingRisks.fit(x,e,w=w))):
        t=time.time(); f(); print(N,"distinct",len(set(x)),l,round(time.time()-t,2),"s",flush=True)
