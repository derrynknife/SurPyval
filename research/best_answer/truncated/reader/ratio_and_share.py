# Theorems 20 and 21 against the package's likelihood, for the statements only
import warnings, numpy as np, surpyval as sp
warnings.simplefilter("ignore")
inf=np.inf
# 21/4: ranges that touch at 5 in one window (2,9], hr 2.5: no member above T, and T is approached
d=sp.SurpyvalData(xl=[2,5],xr=[5,9],n=[3,2],t=np.array([[2,9],[2,9]],float)) if True else None
T=3*np.log(.6)+2*np.log(.4)
from scipy.optimize import minimize
for D in (sp.Weibull,sp.LogNormal,sp.Normal,sp.Logistic):
    best=-inf
    for a in np.geomspace(.3,300,30):
        for z in np.linspace(-3,3,121):
            p=(5*np.exp(-z/a),a) if D is sp.Weibull else (np.log(5)-z/a,1/a) if D is sp.LogNormal else (5-z/a,1/a)
            v=-float(D._neg_ll_func(d,*p,0.,0.,1.,hr=2.5)); best=max(best,v) if np.isfinite(v) else best
    print(D.name,"hr 2.5: highest",round(best,9),"T",round(T,9))
