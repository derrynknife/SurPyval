"""Good Gompertz fits with every group late: does the warning stay away? Truth: shape .1, rate .05, gamma variance .5, entry at 1 or 5; groups kept if all alive. And the hazard is raised as said."""
import numpy as np,warnings,surpyval as sp,collections
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
t=np.array([.5,3.,20.]); print(sp.Gompertz.parameter_names,sp.Gompertz.bounds,sp.Gompertz.Hf(t,.1,.05*1e6)/sp.Gompertz.Hf(t,.1,.05),sp.Gompertz.Hf(t,-.1,.05*1e6)/sp.Gompertz.Hf(t,-.1,.05))
C=collections.Counter()
for s in range(60):
    r=np.random.default_rng([9070,s]); G=[8,30,100][s%3]; k=[4,3,2][s%3]; e=[1.,5.][s%2]; sc=[1.,1e-6,1e6][(s//6)%3]; X=[]
    while len(X)<G:
        u=r.gamma(2,.5); y=np.log1p(.1*r.exponential(1,k)/(u*.05))/.1
        if y.min()>e: X.append(y)
    x=np.concatenate(X)*sc; g=np.repeat(np.arange(G),k)
    for l in ("gamma","lognormal","inverse_gaussian","positive_stable"):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=FrailtyFitter.create(sp.Gompertz,l).fit(x,groups=g,tl=e*sc)
            except Exception as ex: C[l,"REF"]+=1; continue
        H=float(sp.Gompertz.Hf(e*sc,*m.dist_params)); said=any("ran off" in str(w.message) for w in W); C[l,m.maximum,"said" if said else "","H>10" if H>10 else ""]+=1
        if said: print(s,G,e,sc,l,"H %.3g"%H,np.round(m.params,4))
r=np.random.default_rng([9071]); g=np.repeat(np.arange(6),20000); x=10+r.exponential(10,g.size); m=FrailtyFitter.create(sp.Gompertz,"gamma").fit(x,groups=g,tl=10.); print("large alike",m.params,m.maximum)
for c in sorted(C.items(),key=str): print(*c)
