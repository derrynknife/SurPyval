"""Ages in the upper quarter of the greatest (300 to 330), in other units: is a Gompertz frailty or PH still fitted alike?"""
import numpy as np,warnings,surpyval as sp,collections; warnings.simplefilter("ignore")
C=collections.Counter()
for s in range(12):
    r=np.random.default_rng([9170,s]); g=np.repeat(np.arange(20),3); u=r.gamma(2,.5,20)[g]; Z=r.normal(size=(60,1)); x=300+np.log1p(.1*r.exponential(1,60)/(u*.05*np.exp(.4*Z[:,0])))/.1
    for n,f in (("frailty",lambda k:sp.Frailty(sp.Gompertz).fit(x*k,groups=g)),("PH",lambda k:sp.PH(sp.Gompertz).fit(x*k,Z=Z))):
        L={}
        for k in (1.,1e-3,30.,1e3):
            try: m=f(k); L[k]=(-m.neg_ll()+60*np.log(k),m.maximum)
            except Exception as e: L[k]=(-1e9,"REF")
        top=max(v[0] for v in L.values())
        for k,v in L.items(): C[n,k,"short" if v[0]<top-1e-3 else "best",v[1]]+=1
for c in sorted(C.items(),key=str): print(*c)
