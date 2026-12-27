"""Regressions, cures and frailties beside dev, to the bit: small samples, many with a coefficient that runs off."""
import numpy as np,surpyval as sp,warnings,json,sys,time
out=open(sys.argv[1],"w"); INF=np.inf
for s in range(26):
    r=np.random.default_rng([9780,s]); n=[6,8,12,20][s%4]; i=np.arange(n)
    Z=[r.integers(0,2,n)[:,None]*1.,r.normal(size=(n,1)),np.c_[r.integers(0,2,n),r.normal(size=n)],r.integers(0,3,n)[:,None]*1.][s//2%4]
    x=np.round(10*r.weibull(1.5,n)+.5,[0,1][s%2])+.5; c=(r.random(n)<[.2,.5,.7][s%3])*1
    if s%5==0: c[Z[:,0]>0]=1
    if s%5==1: c[np.argsort(Z[:,0])[:n//2]]=1
    if c.all(): c[0]=0
    for wn,kw in (("",{}),("n",dict(n=i%3+1)),("tl",dict(tl=.2*x)),("tr",dict(tr=np.where(c==1,INF,2*x)))):
        for base in ("Weibull","Gumbel","GumbelLEV","Exponential","LogNormal","Gompertz"):
            D=getattr(sp,base)
            F={"PH":lambda:sp.PH(D).fit(x,Z=Z,c=c,**kw),"AFT":lambda:sp.AFT(D).fit(x,Z=Z,c=c,**kw),"PO":lambda:sp.PO(D).fit(x,Z=Z,c=c,**kw),"AH":lambda:sp.AH(D).fit(x,Z=Z,c=c,**kw),"Dist":lambda:sp.Distributional(D).fit(x,Z,c=c,**kw),
               "fr":lambda:sp.Frailty(D).fit(x,Z=Z,c=c,groups=i%3,**kw),"cure":lambda:sp.MixtureCure(D).fit(x,Z,c=c,**kw),"prom":lambda:sp.PromotionTime(D).fit(x,Z,c=c,**kw),"pen":lambda:sp.PH(D).fit(x,Z=Z,c=c,penalizer=.1,**kw)}
            if wn: F={k:F[k] for k in ("PH","AFT","Dist","fr")}
            for k,f in F.items():
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try: m=f(); o=[float(m.neg_ll()).hex(),str(m.maximum),[float(v).hex() for v in np.ravel(m.params)]]
                    except Exception as e: o=["ERR",type(e).__name__,str(e)[:300]]
                out.write(json.dumps([[s,wn,base,k],o,[str(q.message)[:200] for q in w]])+"\n"); out.flush()
