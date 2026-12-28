import numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as T
x=[2.,3,5,7,4,9]; c=[0,0,1,0,0,1]; P={"Normal":None,"Logistic":None,"Gumbel":None,"GumbelLEV":None}
import warnings; warnings.simplefilter("ignore")
for nm in P:
    p=getattr(sp,nm).fit(x,c=c,tl=0).params
    for E in(1e12,1e15,1e16,1e17,1e18,np.inf):
        d=sp.SurpyvalData(x=x,c=c,t=np.c_[np.zeros(6),np.full(6,E)]); print(nm,"%g"%E,T.likelihood_at(getattr(sp,nm),d,p,1.0))
