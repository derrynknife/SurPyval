"""A unit running at 0 whose covariate rules the ridge out: the label should not say that the likelihood is higher elsewhere."""
import numpy as np, warnings, surpyval as sp
from surpyval.univariate.regression.additive_hazards._ridge import find_ridge
r=np.random.default_rng(5); x=np.sort(r.weibull(1.7,20)*5+.2); Z=np.r_[r.uniform(.5,1.5,19),0.]
for nm in ("LogNormalAH","WeibullAH","GammaAH"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=getattr(sp,nm).fit(np.r_[x,0],np.r_[Z,-1.][:,None],c=np.r_[np.zeros(20,int),1])
    print(nm,m.maximum,"| ridge on the data as given:",find_ridge(m.model,m.data,m.params,set()) is not None); [print("   ",str(v.message)[:900]) for v in w]
