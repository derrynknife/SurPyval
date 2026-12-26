"""BirnbaumSaunders, inspected rows: is a refusal ever given where a member beats every edge?"""
import numpy as np, warnings, surpyval as sp
from scipy.stats import norm; from scipy.optimize import minimize
from surpyval.univariate.parametric._maximum_exists import read_data
from collections import Counter
warnings.simplefilter("ignore"); np.seterr(all="ignore"); C=Counter()
for s in range(400):
    rng=np.random.default_rng([s,5]); k=rng.integers(2,5); a=np.sort(rng.choice(np.arange(1.,9),k,False))
    f=rng.integers(0,4,k); 
    if s%2: r=rng.permutation(f)
    else: r=rng.integers(0,4,k)
    x=np.r_[a[f>0],a[r>0]]; c=np.r_[-np.ones((f>0).sum()),np.ones((r>0).sum())]; n=np.r_[f[f>0],r[r>0]]
    if f.sum()==0 or r.sum()==0: continue
    A=read_data(sp.BirnbaumSaunders,sp.SurpyvalData(x,c,n)); half=f.sum()==r.sum()
    # member values against the limit
    # z = u sqrt(x) - v/sqrt(x), u,v>0
    def ll(q): 
        z=np.exp(q[0])*np.sqrt(x)-np.exp(q[1])/np.sqrt(x); return -np.sum(n*np.where(c<0,norm.logcdf(z),norm.logsf(z)))
    best=min((minimize(ll,[p,q],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-13,maxiter=900)) for p in(-3,0) for q in(-3,0)),key=lambda m:m.fun)
    inside=np.all(np.abs(best.x)<6)
    word="refused" if A.refusal else "to beat" if A.limit else "max"
    C[word,"half" if half else "","inside" if inside else "edge"]+=1
    if A.refusal and A.limit is not None and -best.fun>A.limit.log_likelihood+1e-9: print("FAULT",x,c,n,-best.fun,A.limit)
    if A.refusal and inside and A.limit is not None and -best.fun>A.limit.log_likelihood-1e-12: C["check"]+=1
print(dict(C))
