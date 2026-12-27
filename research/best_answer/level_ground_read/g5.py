import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as F
x=np.array([9.6,3.9,4.8,8.8,4.3]); tr=np.array([10,4,5,9,9.]); Z=np.array([2,0,0,3,1.]); n=[1,3,1,1,1]
o=F._back_from_a_limit; j=F.judge_search; on=[0]
def J(*a,**k):
    v=j(*a,**k)
    if on[0]: print("     judged",v.maximum,"at",v.res.fun+7*np.log(1/U),v.res.x,"start",a[3],"nit",getattr(v.res,"nit",None),getattr(v.res,"message",None), "reason",v.reason,v.runaway,v.baseline)
    return v
def b(*a):
    on[0]=1; r=o(*a); on[0]=0; return r
F._back_from_a_limit=b; F.judge_search=J
for U in(1,.02,.001):
    print(U); m=sp.WeibullPH.fit(x*U,Z=Z,tr=tr*U,n=n); print(U,-m.neg_ll()+7*np.log(U),m.maximum)
