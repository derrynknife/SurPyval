import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp; from scipy.optimize import minimize
from surpyval.recurrent import GeneralizedRenewal as GR
src=open("rp1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in L:")]
def data(s):
    g={"np":np,"s":s}; exec("if 1:\n"+body,g); return np.array(g["x"],float),np.array(g["i"]),np.array(g["c"])
for s,nm,k in((18,"Gamma","ii"),(3,"Logistic","i"),(42,"Logistic","ii")):
    x,i,c=data(s); D=getattr(sp,nm); m=GR.fit(x,i=i,c=c,dist=D,kijima=k); first=np.r_[True,i[1:]!=i[:-1]]; gap=np.where(first,x,np.diff(x,prepend=0))
    # the law far out: the life to the first failure, then the constant rate of its tail (Gamma: rate; Logistic: 1/sigma)
    def L(z):
        th=np.exp(z) if nm=="Gamma" else np.array([z[0],np.exp(z[1])]); rate=th[1] if nm=="Gamma" else 1/th[1]
        a=np.where(c[first]==0,D.log_df(gap[first],*th),D.log_sf(gap[first],*th)).sum()-(0 if nm=="Gamma" else first.sum()*D.log_sf(0.,*th))
        return -(a+np.sum((c[~first]==0)*np.log(rate)-rate*gap[~first]))
    z0=np.log(m.model.params) if nm=="Gamma" else np.r_[m.model.params[0],np.log(m.model.params[1])]
    r=min((minimize(L,z0+d,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=4000)) for d in(0,.5,-.5)),key=lambda r:r.fun)
    z=r.x; th=np.exp(z) if nm=="Gamma" else np.array([z[0],np.exp(z[1])])
    print(s,nm,k,"fit q",round(m.q,4),"LL",-m._neg_ll(np.r_[m.q,m.model.params]),m.maximum,"| limit law",-r.fun,"| package's own likelihood there at q=1e2,1e4,1e6",[round(-float(m._neg_ll(np.r_[q,th])),5) for q in(1e2,1e4,1e6)])
