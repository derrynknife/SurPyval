# the exponential law's own best log-likelihood with a far end: exact is 4 log(4/30) - 4 = -12.05961
import numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_limits import _exponential_law as f
x=[2.,3,5,7,4,9]; c=[0,0,1,0,0,1]
for E in(20.,1e3,1e5,1e6,1e8,1e12,1e15,1e16,1e17,1e18,np.inf):
    d=sp.SurpyvalData(x=x,c=c,t=np.c_[np.zeros(6),np.full(6,E)]); print("%g"%E,[float(np.round(v,8)) if i<2 else float(v) for i,v in enumerate(f(d,False))], "side 1 alone",f(d,False,1)[0])
