# one-sample, ages over many decades, inspected once: end beside a grid of my own over the shape. Seeds 0-149 fixed first
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
from scipy.optimize import minimize_scalar
o={}
for s in range(150):
    r=np.random.default_rng([98,s]); n=int(r.choice([40,150])); life=10*r.weibull(r.choice([.15,.25,.4]),n); look=10**r.uniform(-1,2.5,n); c=np.where(life<look,-1,1); f=None if s%5 else {"rate":float(10**r.uniform(-1,1.5))}
    t=time.time()
    try: q=sp.Gompertz.fit(look,c=c,fixed=f); v=(float(q.neg_ll()),str(q.maximum),np.asarray(q.params).tolist(),time.time()-t)
    except Exception as e: v=repr(e)[:90]
    def nll(a,b):
        H=b*(look if a==0 else np.expm1(a*look)/a); return float(H[c==1].sum()-np.log(-np.expm1(-H[c==-1])).sum())
    def pr(a):
        if f: return nll(a,f["rate"])
        L=np.log(np.where(a<0,-a,1/50)) if a else -4; g=np.linspace(L-12,L+8,60); w=[nll(a,np.exp(z)) for z in g]; k=int(np.nanargmin(w)); return min(np.nanmin(w),minimize_scalar(lambda z:nll(a,np.exp(z)),bounds=(g[max(k-1,0)],g[min(k+1,59)]),method="bounded",options=dict(xatol=1e-10)).fun)
    with np.errstate(all="ignore"): G=np.r_[-np.geomspace(1e4,1e-5,260),0,np.geomspace(1e-5,1,30)]; w=[pr(a) for a in G]; k=int(np.nanargmin(w))
    o[s]=(v,w[k],G[k])
pickle.dump(o,open(sys.argv[1],"wb"))
