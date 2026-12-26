# MSE at points: exists/ceiling versus separate search; nasty p
import sys,time,numpy as np, surpyval as sp
from scipy.optimize import minimize
from surpyval.univariate.parametric.fitters import squares_proof as sq
np.seterr(all="ignore")
seed=int(sys.argv[1]); rng=np.random.default_rng(seed); t0=time.time()
D=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal,sp.Logistic,sp.Gumbel,sp.GumbelLEV,sp.Exponential,sp.Rayleigh]
print("last-only:",[(d.name,sq.best_exists(d,[1.,2.,3.],[0,0,.6]),sq.least_squares_ceiling(d,[1.,2.,3.],[0,0,.6],[2.9,50.] if d.name in("Weibull","LogLogistic") else [2.9,.02])) for d in (sp.GumbelLEV,sp.Gumbel,sp.Normal)]) if seed==1 else 0
N=pr=beat=none=viol=0; bad=[]
from collections import Counter
C=Counter()
while time.time()-t0<50:
    d=D[N%9]; N+=1; k=int(rng.integers(2,9)); 
    x=np.sort(np.round(np.exp(rng.normal(0,rng.choice([.05,1,3]),k)),4)); x=np.unique(x); k=len(x)
    if k<2: continue
    p=np.sort(rng.random(k)**rng.choice([.2,1,4])); 
    if rng.random()<.3: p=np.round(p,1); p=np.minimum(p,.95)
    law=sq._LINES[d.name+"_"]; 
    pt=sq._plotted(d,x,p)[1]
    def S(t):
        b=law.only or np.exp(t[1]); return float(np.sum((np.exp(law.law.log_ff(b*(pt.y-t[0])))-pt.p)**2))
    w=np.ptp(pt.y)
    best=(np.inf,None)
    for m in np.linspace(pt.y[0]-w,pt.y[-1]+w,7):
        for lb in (0.,2.):
            r=minimize(S,[m,lb-np.log(w)],method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-13,maxiter=300))
            if r.fun<best[0]: best=(r.fun,r.x)
    # a proof asked at a point off the best
    t=best[1]+rng.normal(0,rng.choice([0,1e-3,.1,1]),2); b=law.only or np.exp(t[1])
    pa=np.array(law.back(t[0],b),float); 
    c=sq.least_squares_ceiling(d,x,p,pa); e=sq.best_exists(d,x,p,best[0])[0]; C[(d.name,e)]+=1
    if c is None or c.short_by is None: none+=1; continue
    pr+=c.better is None; beat+=c.better is not None
    low=S(t)-c.short_by
    if best[0]<low-1e-9: viol+=1; bad.append((d.name,x.tolist(),p.tolist(),best[0],low))
    if c.better is None and k>2 and S(t)-best[0]>2e-6*S(t)+2e-12: viol+=1; bad.append(("proven off",d.name,x.tolist(),p.tolist(),S(t),best))
print(seed,"N",N,"proven",pr,"beaten",beat,"undecided",none,"violations",viol); print(bad[:3]); print({a:b for a,b in C.items() if a[1] is not True})
