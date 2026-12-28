import numpy as np
from surpyval.univariate.parametric import _rate_across as R
for q in(-.5,.3,.7,1.5):
    p,v,ok=R.pieces_across(np.array([0.]),np.array([1.]),np.array([0]),lambda t,b:(1-t)**q,False); print("right end, power",q,"%.1e"%abs(v.sum()*(q+1)-1))
