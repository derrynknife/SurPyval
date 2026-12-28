"""induced_cb with other choices of what the search is given: rule.py inside_cov inside_slope edge_slope"""
import sys,numpy as np; from surpyval.degradation import _induced_lr as I; from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion as LR
_ic,_is,_es=map(int,sys.argv[4:7]); reg=I.InducedFit.region
def region(self):
    R=reg(self); H=self._hessian(self.theta); cov=None
    try: np.linalg.cholesky(H); cov=np.linalg.inv(H); inside=True
    except np.linalg.LinAlgError: inside=False
    g=dict(neg_ll_grad=self.neg_ll_grad) if (_is if inside else _es) else {}
    return LR(self.neg_ll,self.theta,R.names,[(None,None)]*len(R.names),set(),cov if _ic and inside else None,**g)
I.InducedFit.region=region; sys.argv=sys.argv[:4]; exec(open("rb/run.py").read())
