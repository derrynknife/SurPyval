# _warn_apart by hand, and a side whose record is swapped while the check runs: nothing kept is lost
import warnings,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _likelihood_ratio as M
x=np.array([1.2,.9,1.6,.7,1.1,1.4,.5]); u=2.**-20
for f,nm in((sp.Normal,"mu"),(sp.LogNormal,"mu"),(sp.Exponential,"failure_rate"),(sp.Weibull,"beta")):
    m=f.fit(x*u); m._lr_said_in=u
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m._warn_apart(nm,1.5,.05,"two-sided"); print(f.name,nm,str(w[0].message)[150:330])
