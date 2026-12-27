"""_conditional_cov where a step gives an infinite likelihood, not an error"""
import numpy as np; from surpyval import Weibull; from surpyval.multistate._truncation import _conditional_cov
for past in ("inf","nan","ValueError"):
    class J: models=[Weibull.from_params([2e5,.7]),Weibull.from_params([3.,1.5])]; est=np.array([2e5,.7,3.,1.5])
    def nl(models):
        at=np.concatenate([np.log(m.params) for m in models])
        if at[0]>np.log(J.est[0])+1e-9:
            if past=="ValueError": raise ValueError("x")
            return float(past)
        return float(np.sum((at-np.log(J.est))**2))
    with np.errstate(all="ignore"): print(past,np.sqrt(np.diag(_conditional_cov(J,np.array([False]*4),nl))))
