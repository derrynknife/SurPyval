"""Exponential with a positive stable frailty: the best over theta along the rate."""
import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
from scipy.optimize import minimize_scalar
src=open("off.py").read(); exec(src[src.index("T0="):src.index("for si,")]); S={a[0]:a[1:] for a in sets}
for nm in ("sim4","sim1","issue","sim0"):
    x,g,tl=S[nm]; F=FrailtyFitter.create(sp.Exponential,"positive_stable"); m=F.fit(x,groups=g,tl=tl); D=m._fit_data; out=[]
    for e in (1,2,3,5,8,12,20,40,72,100,150,200,300):
        f=lambda l:(lambda y:y if np.isfinite(y) else 1e9)(float(F._neg_ll_of(np.array([10.**e,1-np.exp(l)]),D,0)))
        G=np.linspace(-9,-.02,300); k=int(np.argmin([f(l) for l in G])); r=minimize_scalar(f,bounds=(G[max(k-1,0)],G[min(k+1,299)]),method="bounded",options=dict(xatol=1e-12)); out.append("1e%d:%.6f"%(e,-r.fun))
    print(nm,"fit rate %.3g theta %.4f ll %.6f %s"%(m.params[0],m.params[1],-m._neg_ll,m.maximum),*out)
