"""A left-censored failure of cause A beside a cause B that comes first: the Bayesian likelihood against the other (which matched 60 digits)."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J; from surpyval.univariate.competing_risks.parametric._joint_bayes import JointCompetingRisksTarget as T
D=[sp.Weibull,sp.LogNormal]; t=np.array([[0.,np.inf]]); e=np.array(["A"],dtype=object)
print("columns: Weibull scale, shape, LogNormal mu, sigma | Bayesian, other")
for hi,th in ((10.2767,[12.158,12.492,.6578,.10774]),(10.,[12,6.,2.,.1]),(10.,[12,6.,1.5,.1]),(10.,[12,12.,2.,.2]),(10.,[12,12.,1.5,.2]),(10.,[12,3.,2.,.3])):
    x=np.array([[hi,hi]]); a=T(["A","B"],D,x,np.array([-1]),np.ones(1),e,t).log_lik(np.array([th]))[0]; d=J.prepare(["A","B"],D,x,np.array([-1]),np.ones(1),e,t); d.adapt(np.array(th)); print(th,"by",hi,"| %.6f %.6f"%(a,-J.neg_ll(np.array(th),d)))
