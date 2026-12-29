# units without a window, running and found failed, beside failures in windows: can the level law be reached? a hard look over the family
import warnings,numpy as np,surpyval as sp; from scipy.optimize import minimize
from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W
D=sp.GeneralizedGamma; print(sp.__file__)
def hard(d,n=40):
    r=np.random.default_rng([155,0]); f=lambda z:(lambda q:q if np.isfinite(q) else 1e300)(float(D._neg_ll_func(d,z[0],np.exp(min(z[1],25)),z[2],0.,0.,1.))); c=[]
    with np.errstate(all="ignore"):
        for i in range(1500): z=[r.normal(2,1)*10**r.uniform(0,3),r.uniform(-3,9),r.choice([-1,1])*10**r.uniform(-3,2.5)]; c.append((f(z),z))
        c.sort(key=lambda q:q[0]); return max((-m.fun,m.x.tolist()) for m in (minimize(f,z,method="Nelder-Mead",options=dict(maxfev=3000,xatol=1e-9,fatol=1e-11)) for q,z in c[:n]))
for nm,x,c,tl,tr in (("both kinds",[2.5,4,7,12,19,28,10,10,10,10],[0]*6+[1,-1,1,-1],[2]*6+[0]*4,[30]*6+[np.inf]*4),("both kinds, more",[2.5,4,7,12,19,28,5,10,20,5,10,20],[0]*6+[1,1,1,-1,-1,-1],[2]*6+[0]*6,[30]*6+[np.inf]*6),("running only",[2.5,4,7,12,19,28,10,10],[0]*6+[1,1],[2]*6+[0]*2,[30]*6+[np.inf]*2)):
    d=sp.SurpyvalData(np.array(x,float),c=c,t=np.c_[tl,tr].astype(float)); law=W.best_law(D,d)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=D.fit(np.array(x,float),c=c,t=np.c_[tl,tr].astype(float))
    print(nm,"| law",law,"| fit",m.maximum,-m.neg_ll(),m.params,"| hard look",hard(d)); print("    said:",[str(i.message)[:330] for i in w])
