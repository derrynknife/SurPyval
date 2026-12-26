import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
for s in range(12):
    r=np.random.default_rng([9072,s]); u=r.gamma(2,.5,20); g=np.repeat(np.arange(20),3); x=np.log1p(.1*r.exponential(1,60)/(u[g]*.05))/.1
    for sc in (1,10,100,1e3,1e4,1e5):
        m=sp.GompertzFrailty.fit(x*sc,groups=g) if hasattr(sp,"GompertzFrailty") else sp.Frailty(sp.Gompertz).fit(x*sc,groups=g); p=m.params; print(s,sc,m.maximum,np.round([p[0]*sc,p[1]*sc,p[2]],5),"ll in one unit %.6f"%(-m._neg_ll+60*np.log(sc)))
